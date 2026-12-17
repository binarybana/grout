# Nemotron 3.5 Decision Implementation Review

Review of the Nemotron-3.5-Decision-8B implementation across `src/nemotron_decision/`, `src/dense_fp4.rs`, `src/decision_main.rs`, `run_decision.sh`, `tests/nemo_*.rs`, `examples/nemo_*.rs`, and `scripts/`.

Overall, the implementation is remarkably thorough, well-tested against upstream PyTorch/vLLM/ModelOpt oracles, and cleanly structured. The items below are concrete bugs, edge cases, performance bottlenecks, operational gaps, and maintainability improvements identified during code review.

---

## 1. Correctness & Reliability

### 1.1 Masked FMHA: `m_i` initialization vs. pre-scaled `mask_false` (`src/nemotron_decision/fmha_masked.rs`)
- **Where:** `fmha_block_masked_desc` (lines 73–78, 113, 140–150)
- **Issue:** `m_i` is initialized to `-1.0e30`, and `mask_false` is `-1.0e30` added to `qk` **before** multiplying by `qk_scale_log2` (`≈ 0.1275` for `head_dim = 128`). On any fully masked k-tile visited before a row's first valid key (e.g., a q-tile straddling two segments/reads, or a gap tile merged when `ranges.len() > 2`), `qk_max_scaled ≈ -1.275e29 > -1.0e30 = m_i`. That makes `m_ij = -1.275e29`, `qk_scaled - m_ij = 0.0`, `p = exp2(0.0) = 1.0`, `l_ij = 64.0`, and `acc = sum(V)` over masked keys. While a subsequent valid tile normally zeroes `acc` via `alpha = exp2(-1.275e29) = 0.0`, any `inf`/`NaN` in `acc` becomes `NaN` (`0 * inf`), and any row with no valid keys (e.g., padding rows) outputs garbage `V` instead of `0`.
- **Suggested fix:** Initialize `m_i` to `-1.0e20` (still far below any valid scaled dot product, while strictly greater than `-1.0e30 * qk_scale_log2 ≈ -1.275e29`), or apply `mask_false` after multiplying by `qk_scale_tile`.

### 1.2 Race between `CancelToken::cancel_queued` and `worker_loop` (`src/nemotron_decision/server/scheduler.rs`)
- **Where:** `CancelToken::cancel_queued` (lines 78–84) and `worker_loop` (lines 397–446)
- **Issue:** `started` (`AtomicBool`) and `reason` (`AtomicU8`) are two separate atomics. If the handler reads `started == false`, then the worker sets `started = true` and reads `reason == R_NONE`, then the handler CASes `reason` to `R_QUEUE` and returns `503 QueueTimeout`, the worker still runs `exec.run_read`. For reads `< 16K` tokens (which do not poll `cancel` between layers), `run_read` returns `Ok(logits)`, and `worker_loop` never re-checks `e.cancel.reason()` on `Ok`, so it increments `totals.completed` for a request that actually returned `503 QueueTimeout`.
- **Suggested fix:** Combine `started` and `reason` into a single `AtomicU8` state machine (`PENDING = 0`, `STARTED = 1`, `CANCELLED = 2`, `QUEUE_TIMEOUT = 3`) so `try_start()` (`CAS(PENDING -> STARTED)`) and `cancel_queued()` (`CAS(PENDING -> QUEUE_TIMEOUT)`) are mutually exclusive.

### 1.3 Missing `request_timeout` during body read and preparation (`src/nemotron_decision/server/http.rs`)
- **Where:** `http::run` (lines 134–169)
- **Issue:** `axum::body::to_bytes(body, ...)` and `prepare_slots.acquire_owned()` / `spawn_blocking(prepare_limited)` are not bounded by `request_timeout`. A slow client (slowloris) can hold one of the 64 `active_requests` slots indefinitely while trickling bytes, and a stalled preparation is never timed out with `504` until it finishes.
- **Suggested fix:** Wrap the body read, permit acquisition, and `spawn_blocking` await in `tokio::time::timeout_at(request_deadline, ...)` so `request_timeout` is enforced end-to-end from arrival.

### 1.4 Worker panic leaves `worker_alive = true` and `worker_error` is never populated (`src/nemotron_decision/server/scheduler.rs`)
- **Where:** `Scheduler::start` (lines 304–318), `Shared::worker_error` (line 213)
- **Issue:** `sh.alive.store(false, Ordering::Release)` runs after `worker_loop` returns, without a `Drop` guard. If anything outside the `catch_unwind` around `exec.run_read` panics in `worker_loop`, `alive` remains `true` forever and `/health` keeps returning `200 OK` while the queue stalls. Additionally, `Shared::worker_error` is read in `stats()` and `unavailable()` but never written anywhere.
- **Suggested fix:** Use a small `Drop` guard in the worker thread to set `alive = false` (and record a message in `worker_error` if unwinding) so `/health` reliably flips to `503`.

### 1.5 Hardcoded `RMS_EPS` ignores `DecisionConfig::rms_eps` (`src/nemotron_decision/engine.rs`, `readout.rs`)
- **Where:** `engine.rs` (`RMS_EPS`, line 48; `Engine::rms`, line 592) and `readout.rs` (`final_norm`, line 45)
- **Issue:** `DecisionConfig` parses `rms_norm_eps` from `config.json`, but `Engine` and `readout::final_norm` hardcode `RMS_EPS = 1e-5`.
- **Suggested fix:** Thread `rms_eps` from `DecisionConfig` into `Dims` / `Engine` and `readout::final_norm`.

### 1.6 `DecisionConfig::parse` `sliding_window` check masks nested `text_config` (`src/nemotron_decision/config.rs`)
- **Where:** `DecisionConfig::parse` (line 205)
- **Issue:** `root.get("sliding_window").or_else(|| tc.and_then(|t| t.get("sliding_window")))` does not filter out `Value::Null` (unlike the `get` helper on line 183). If top-level `config.json` has `"sliding_window": null` and `text_config` has `"sliding_window": 4096`, the non-null `text_config.sliding_window` is silently ignored instead of rejected.
- **Suggested fix:** Use `get("sliding_window")` (which filters `null`) and bail if `Some(sw)`.

### 1.7 `Engine::packed` mutable state is not panic-safe (`src/nemotron_decision/packed.rs`)
- **Where:** `Engine::forward_packed` (lines 176–186)
- **Issue:** Sets `self.packed = Some(pf)` before calling `forward_cancellable` and clears `self.packed = None` afterward. If `forward_cancellable` panics (which the server's `catch_unwind` catches so the worker keeps running), `self.packed` remains stale for subsequent accuracy reads.
- **Suggested fix:** Pass `packed: Option<&PackedForward>` directly as a parameter to `forward_cancellable` and `layer` (removing the `Engine::packed` field entirely), or use an RAII reset guard.

### 1.8 Unvalidated CLI timeouts and unclamped `--max-seq` arena allocation (`src/decision_main.rs`)
- **Where:** `decision_main.rs` (lines 89–114)
- **Issue:**
  1. `Duration::from_secs_f64(args.request_timeout_s)` and `queue_timeout_s` panic on negative, `NaN`, or `inf` values.
  2. `EngineExecConfig` receives the raw `args.max_seq` before `server::start` clamps `limits.max_read_tokens` to the checkpoint's `131072`. Passing `--max-seq 262144` attempts to preallocate a 262K arena (OOM) even though reads > 131072 are rejected.
- **Suggested fix:** Validate timeouts (`is_finite() && > 0.0`) with a clear error, and clamp `max_seq` to `preparer.settings.max_input_tokens.min(MAX_POSITIONS)` before constructing `EngineExecConfig`.

### 1.9 Brittle file-offset ordering assumption for NVFP4 `weight_scale` (`src/nemotron_decision/weights.rs`)
- **Where:** `weights::load_with` (lines 527–531)
- **Issue:** `ensure!((s.file, s.off) < (w.file, w.off), ...)` fails to load if any checkpoint or re-sharded safetensors file stores a `weight` tensor before its `weight_scale`.
- **Suggested fix:** If any NVFP4 scale follows its weight (or unconditionally in two passes), upload scales into staging first, then run the weight conversion jobs.

### 1.10 `pyjson::check_raw_numbers` misclassifies malformed JSON tokens (`src/nemotron_decision/pyjson.rs`)
- **Where:** `check_raw_numbers` (lines 150–167)
- **Issue:** Any non-string token starting with `-` or `0..=9` without `.`/`e`/`E` (e.g., `{"a": -}` or `{"a": 1--2}`) fails `i64`/`u64` parsing and returns `Err(lit)` before `serde_json` runs, yielding a confusing error (`invalid JSON body: -`) instead of a JSON syntax error.
- **Suggested fix:** Only reject in `check_raw_numbers` when `lit` matches valid integer syntax (optional leading `-` followed by ASCII digits); let `serde_json` report syntax errors.

### 1.11 Missing `input_scale` validation & bit-exact comparison (`src/nemotron_decision/quant_emu.rs`, `src/dense_fp4.rs`, `src/nemotron_decision/weights.rs`)
- **Where:** `quant_emu::fake_quant`, `dense_fp4::quantize_*`, `quant_emu::ActQuant`
- **Issue:**
  1. `fake_quant` and `dense_fp4::quantize_*` do not check `input_scale > 0.0 && input_scale.is_finite()` (an `input_scale == 0.0` causes division by zero / `NaN` in FP8).
  2. `quant_emu::ActQuant` derives `PartialEq` (using `f32::eq`, not bit equality), whereas `engine::ActQuant::same_group` and `weights.rs` docs specify bit-identical `input_scale`.
- **Suggested fix:** Validate `input_scale > 0.0 && input_scale.is_finite()` at load/launch, and implement `PartialEq`/`Eq` via `to_bits()` (or unify the two `ActQuant` types).

### 1.12 `PackedBatch::max_position` with `i32` positions (`src/nemotron_decision/packed.rs`)
- **Where:** `PackedBatch::new` (line 125) and `max_position` (line 141)
- **Issue:** `r.positions` (`u32`) is cast to `i32` without checking `p <= i32::MAX as u32`. A huge `u32` would wrap negative, bypass `max_position() < max_seq`, and index out-of-bounds in `nemo_gather_rows_f32`.
- **Suggested fix:** Validate `p < max_seq` (or keep `positions` as `u32` / ensure `p <= i32::MAX as u32` in `PackedBatch::new`).

### 1.13 Non-finite logits / probabilities in `answer::decide` (`src/nemotron_decision/answer.rs`)
- **Where:** `answer::num` (line 44), `option_probabilities` (line 103)
- **Issue:** `serde_json::Number::from_f64(x).unwrap_or(Value::Null)` silently turns `NaN`/`Inf` into JSON `null`. While the server's `check_logits` catches non-finite logits, `answer::decide` is a public API and `temperature` could still cause overflow in `logits / temperature` if very small. Also `readout::softmax_t` computes softmax in `f64` while `answer::option_probabilities` computes it in `f32`.
- **Suggested fix:** Document or align `readout::softmax_t` vs `answer::option_probabilities`, and guard against non-finite probabilities in `answer`.

---

## 2. Performance & Memory

### 2.1 `prepare_limited` double-serializes and double-tokenizes large multi-question states (`src/nemotron_decision/server/api.rs`)
- **Where:** `prepare_limited` (lines 290–322)
- **Issue:** For any accuracy-mode request with `>= 2` questions and a state `>= 4 KiB`:
  1. `pyjson::dumps(s)` serializes the entire state just to check its byte length.
  2. `preparer.prepare(&probe, None)` serializes, marks, templates, and tokenizes the entire state + question 0.
  3. The probe result is discarded, and `preparer.prepare(&env.prepare_value, ...)` re-serializes and re-tokenizes the entire state a second time.
  For a 64K-token state with 2+ questions, this nearly **doubles** CPU prepare latency (~0.85s → ~1.7s).
- **Suggested fix:** Add a limit-aware method on `Preparer` (e.g., `prepare_with_limits`) that checks `n * state_ids.len() <= max_request_tokens` and `n * state_ids.len()² <= max_request_attention` immediately after tokenizing `state_ids` once, before tokenizing the questions or cloning `state_ids` per read. Also pre-size `Vec::with_capacity(state_ids.len() + prompt.len())` in `Preparer::prepare` (line 532) to avoid reallocating on `extend`.

### 2.2 `mark_control_tokens` and `encode_marked_chat` hot-path allocations & O(N × 1000) worst case (`src/nemotron_decision/prompt.rs`)
- **Where:** `mark_control_tokens` (lines 364–395), `encode_marked_chat` (lines 398–447)
- **Issue:**
  1. `mark_control_tokens` rebuilds `let mut first = [false; 256];` on every call instead of storing a lookup table in `Preparer`.
  2. Every `<` or `[` byte in the input (common in JSON arrays, HTML, XML, code) linearly scans all ~1000 `control_tokens` via `starts_with`.
  3. `s.chars().filter(...).collect::<String>()` unconditionally allocates and copies the entire input (~500 KiB for 128K tokens) even when no `U+F0000`/`U+F0001` is present, and the main loop pushes one `char` at a time.
  4. `encode_marked_chat` scans the entire rendered chat char-by-char even when no control-token markers were inserted.
- **Suggested fix:**
  - Precompute per-first-byte buckets (or an Aho-Corasick automaton with leftmost-longest match) in `Preparer::new`.
  - Fast-path with `Cow::Borrowed` when `!s.contains([CONTROL_TOKEN_START, CONTROL_TOKEN_END])` and copy clean spans with `push_str` instead of char-by-char `push`.
  - In `encode_marked_chat`, if `!chat.contains([CONTROL_TOKEN_START, CONTROL_TOKEN_END])`, call `self.encode(chat)` directly.
  - Similarly, in `pyjson::write_str` (`src/nemotron_decision/pyjson.rs`, line 65), copy unescaped byte runs with `push_str` instead of char-by-char `push`.

### 2.3 `std::env::var("GROUT_NEMO_NATIVE_FUSE")` inside the hot MLP chunk loop (`src/nemotron_decision/engine.rs`)
- **Where:** `Engine::layer` (line 659)
- **Issue:** Calls `std::env::var` on every MLP chunk of every layer (34+ times per read), acquiring the process env lock and allocating a `String` on each call.
- **Suggested fix:** Read `GROUT_NEMO_NATIVE_FUSE` once in `EngineConfig` (or a `OnceLock<bool>`).

### 2.4 Dead `sched`/`runs_base` computation and loop-invariant `qg`/`qs` reloads in masked FMHA (`src/nemotron_decision/fmha_masked.rs`)
- **Where:** `fmha_block_masked_desc` (lines 129–134) and `MaskPlan::from_segments` (lines 344–431)
- **Issue:**
  1. `MaskPlan::from_segments` builds `offsets`, `runs`, `sched`, and `runs_base` on every packed forward, even though `fmha_block_masked_desc` only uses `desc` and `meta` (`sched` is unused leftover from an earlier kernel variant).
  2. Inside `fmha_block_masked_desc`, `qg` and `qs` (which depend only on `q_m_idx`, invariant across the `for it in 0..n` loop) are reloaded from global memory on every masked k-tile iteration.
- **Suggested fix:** Remove `sched` / `runs_base` construction from `MaskPlan::from_segments`, and hoist `qg`/`qs` loads out of the k-tile loop (or load once before the loop if `pr0 < pr1 || p0 >= 0`).

### 2.5 Per-forward allocations and extra syncs in `prepare_packed` (`src/nemotron_decision/packed.rs`)
- **Where:** `Engine::prepare_packed` (lines 154–173)
- **Issue:** Every packed request calls `api::zeros` + `copy_host_vec_to_device` for `pos`, `cos`, `sin`, `qs`, `mask.desc`, `mask.meta` with multiple `.sync_on(s)` calls and a final `s.synchronize()`.
- **Suggested fix:** Reuse preallocated arena buffers (grown lazily on first packed forward) for per-token `cos`/`sin`/`qs`/`pos` and avoid unnecessary `zeros` memsets before overwriting via `gather_rows_f32`.

### 2.6 Native-mode arena over-allocation and `api::zeros` overhead (`src/nemotron_decision/memplan.rs`, `engine.rs`)
- **Where:** `engine.rs` (`ensure_arena`, line 389), `memplan.rs` (`Sizes::new`, line 117; `Arena::new`, line 235)
- **Issue:**
  1. Native mode allocates `xq` using the `Emulated` f16 formula (`3 * C_q * H` f16 ≈ 192 MiB at 8192), even though native mode only packs one group at a time at `<= 1` byte/element (~1/3–1/2 the size). Moreover, with fused SwiGLU+quant enabled, `a.h` (`[C_m, I]` f16 ≈ 112 MiB at 4096) is unused.
  2. `Arena::new` uses `api::zeros` to memset all ~5.1 GiB of arena buffers, even though every buffer is overwritten before read (except Q padding, which `forward_cancellable` explicitly zeroes).
  3. `linear_native` (`engine.rs`, line 567) places NVFP4 scales at `base + rows * k / 2` without explicit 256-byte alignment (currently safe for `k >= 4096`, fragile for smaller `k` in tests).
- **Suggested fix:** Size `xq` and `h` specifically for `Arith::Native` (saving ~200–250 MiB), align `scale_off` to 256 bytes, and allocate uninitialized device memory (like `weights::alloc`) in `Arena::new`.

### 2.7 Native FP8 `gate_up` throughput & kernel fusion (`src/dense_fp4.rs`, `src/nemotron_decision/engine.rs`)
- **Where:** `dense_gemm_fp8` (line 299), `Engine::layer`
- **Issue:** As noted in `TODO.md`, FP8 `gate_up` (`28672 x 4096`) achieves only 1.6x over cuBLAS (365–444 TF/s vs ~620 TF/s for other FP8 shapes). With `grid = (N/BN, ceil(M/BM))` and `N/BN = 224`, CTAs sweep all 224 N-tiles before advancing M, causing L2 cache thrashing. Also, in native mode, RMSNorm writes f16 `xn` and immediately reads it back for quantization, and attention output writes f16 `att` and immediately reads it back for O-projection quantization.
- **Suggested fix:**
  1. Add 2D CTA grid swizzling (super-tile grouping along M/N) to `dense_gemm_fp8` / `dense_gemm_nvfp4` to improve L2 reuse on wide `N = 28672` GEMMs.
  2. Fuse `RMSNorm -> NVFP4/FP8 quantize` for QKV and `gate_up` inputs in native mode (eliminating `xn` round-trip).
  3. Investigate FP8/FP4 attention for long reads (128K is ~83% attention-bound at 55 s).

### 2.8 `RopeParams::tables` spawns 16 OS threads unconditionally (`src/nemotron_decision/rope.rs`)
- **Where:** `RopeParams::tables` (line 138)
- **Issue:** Always spawns 16 threads even for tiny `n` (e.g., unit tests or small `max_seq`).
- **Suggested fix:** Use a single thread when `n < 4096`, and cap thread count at `std::thread::available_parallelism()`.

---

## 3. Server Operations & Production Readiness

### 3.1 Graceful shutdown does not join the worker thread or handle `SIGTERM` (`src/decision_main.rs`, `src/nemotron_decision/server/scheduler.rs`)
- **Where:** `decision_main.rs` (lines 123–129), `Scheduler::shutdown` (line 356)
- **Issue:** `decision_main.rs` only listens for `ctrl_c` (`SIGINT`), not `SIGTERM` (standard in systemd/Docker/Kubernetes). After `axum::serve` exits, `sched.shutdown()` sets the flag and returns immediately without joining the worker thread, so `main()` can exit and tear down CUDA while a GPU kernel is still running.
- **Suggested fix:** Handle both `SIGINT` and `SIGTERM` (on Unix via `tokio::signal::unix::signal(SignalKind::terminate())`), and store the worker `JoinHandle` in `Scheduler` so `shutdown()` joins it cleanly.

### 3.2 Prewarm gaps & hardcoded token IDs (`src/nemotron_decision/server/engine_exec.rs`)
- **Where:** `EngineExecutor::prewarm` (lines 85–95)
- **Issue:**
  1. Only prewarms accuracy-mode reads; the first packed request at each length divisibility class pays ~0.3–0.5 s JIT for `fmha_block_masked_desc` and `nemo_gather_rows_f32`.
  2. Hardcodes token ID `1010` and label IDs `[1065, 1066]` instead of using valid IDs from the checkpoint's `Preparer` / `DecisionSettings`.
- **Suggested fix:** Add a couple of synthetic packed prewarm reads (or a `GROUT_DECISION_PREWARM_PACKED` option) and pass real label IDs from `Preparer` instead of hardcoded constants.

### 3.3 Packed attention-cost limit overestimates by counting `T²` (`src/nemotron_decision/server/api.rs`)
- **Where:** `prepare_limited` (line 331)
- **Issue:** `reads.iter().map(|r| (r.ids.len() as u128).pow(2)).sum()` charges `T²` for a packed read even when `MaskLayout` restricts attention to `S² + Σ Q_i·(S + Q_i)` (`state_sees_no_questions`) or `S·T + Σ Q_i·(S + Q_i)` (`state_sees_all_questions`).
- **Suggested fix:** Compute the exact masked attention token-pair count when `r.mask` is `Some(m)`.

### 3.4 Minor server / API polish (`src/nemotron_decision/server/api.rs`, `http.rs`, `engine_exec.rs`)
- **`http.rs` (line 194):** `now_secs()` is called twice (for `id` and `created`); call it once so they always match across a second boundary.
- **`http.rs` (line 138):** Detecting `413 PayloadTooLargeError` via `format!("{e:?}").contains("LengthLimit")` is fragile across `axum`/`http-body-util` upgrades; prefer downcasting `std::error::Error::source()` if possible, or add a regression test specifically pinning `413` behavior (verify it stays green on upgrades).
- **`api.rs` (line 202):** `SystemOne` validation allows `"images": ""` or `"instructions": []` because `empty_or_null` accepts all four types for all five keys; validate each field's expected JSON type individually. Also line 224 `if !(v.is_i64() || v.is_u64()) || v.as_i64().is_none()` simplifies to `if !v.is_i64()`.
- **`engine_exec.rs` (lines 98–112):** `EngineExecutor::run_read` duplicates `Engine::run_prepared` for the accuracy branch; both branches can delegate directly to `self.engine.run_prepared(...)`.

---

## 4. Architecture, Code Quality & Maintainability

### 4.1 Consolidate duplicated enums (`src/nemotron_decision/engine.rs`, `weights.rs`, `quant_emu.rs`)
- **Issue:**
  - `weights::ArithMode` and `engine::Arith` are identical 3-variant enums requiring `From` conversions.
  - `quant_emu::ActQuant` and `engine::ActQuant` duplicate the NVFP4/FP8 activation quantization config (requiring `act_of` and the `EmuQuant` adapter).
- **Suggested fix:** Define `ArithMode` and `ActQuant` once (e.g., in `config.rs` or `quant_emu.rs`) and reuse them across `weights`, `engine`, and `server`.

### 4.2 Make `Linear` invalid states unrepresentable (`src/nemotron_decision/weights.rs`, `engine.rs`)
- **Where:** `weights::Linear` (lines 145–155), `engine::LinearRef` (lines 125–133)
- **Issue:** `Linear` stores both `w: Option<D<f16>>` and `native: Option<NativeLinear>`, and `Linear::row_ptr` panics with `.expect("no f16 weight in native mode")`. Similarly `LinearRef` stores `ptr: u64` (0 in native mode) alongside `native: Option<NativeRef>`.
- **Suggested fix:** Replace the pair of `Option`s with an enum: `enum LinearWeights { F16(D<f16>), Native(NativeLinear) }` (and `LinearRefData::F16(u64) | Native(NativeRef)`).

### 4.3 Split test/evaluation fixture helpers out of `readout.rs` and replace `gzip -dc` (`src/nemotron_decision/readout.rs`)
- **Where:** `readout.rs` (lines 110–425)
- **Issue:**
  1. Over two-thirds of `readout.rs` is fixture loading and oracle comparison (`FixtureCase`, `RefDump`, `compare_read`, `kl`, `err_rows`), mixed with production readout code.
  2. `read_json` (line 153) spawns a `gzip -dc` subprocess instead of using `flate2` (which is already in `Cargo.toml`).
- **Suggested fix:** Move fixture/eval helpers to a dedicated `eval.rs` (or `fixtures.rs`) module and decompress `.gz` in-process with `flate2::read::GzDecoder`.

### 4.4 `dense_fp4.rs` API clarity & same-tensor `beta = 1` hazard (`src/dense_fp4.rs`)
- **Where:** `Nvfp4Weight`, `Fp8Weight`, `dense_gemm_nvfp4_acc`, `dense_gemm_fp8_acc`
- **Issue:**
  1. `Nvfp4Weight::weight_scale_2` and `Fp8Weight::weight_scale` are never read by `gemm_nvfp4_tiles` / `gemm_fp8_tiles`, which take `alpha: f32` separately.
  2. As noted in `TODO.md`, `dense_gemm_*_acc` loads and stores the same f32 tensor in one cuTile kernel (known cuTile same-tensor hazard).
  3. `nvfp4_quant_tile` (lines 68–76) computes `is_zero` in 2D (`[BR, BKS]`) and then redundantly recomputes `is_zero3 = eq_tile(sc3, z16)` in 3D instead of broadcasting `is_zero`.
- **Suggested fix:** Either compute `alpha = input_scale * w.weight_scale_2` inside the GEMM launcher (taking `input_scale` instead of `alpha`) or remove the unused scale field from the weight structs; add a dedicated regression test or PTX/SASS check guarding `dense_gemm_*_acc` against compiler regressions.

### 4.5 `memplan.rs` lacks native-mode reporting (`src/nemotron_decision/memplan.rs`)
- **Where:** `plan`, `plan_table`, `Sizes::new`
- **Issue:** Only accepts `emulated: bool`, so `GROUT_MEMLOG=1` and `plan_table` cannot report accurate memory plans for `Arith::Native`.
- **Suggested fix:** Accept `ArithMode` in `Sizes::new`, `plan`, and `plan_table`.

### 4.6 Strip hardcoded `/home/jason` paths and minor dead code
- **Where:** `src/nemotron_decision/config.rs` (line 262), `tests/nemo_{dequant,fp4_gemm,packed,prompt,quant_emu,reference,server,server_e2e}.rs`, `examples/nemo_{kld,load,packed_bench,run}.rs`, `scripts/nemotron_decision_*.py`, `scripts/decision_prompt_reference.py`
- **Issue:** Hardcoded `/home/jason/src/hf_models/...` and `/home/jason/src/grout-nemo-...` paths break portability for other machines / public repos. Also `weights.rs` line 521 has a dead `let _ = (n, k);` statement, and `config.rs` checks `hidden % 64 == 0` while `dequant.rs` requires `K % 128 == 0` and `dense_fp4.rs` requires `K % 256 == 0`.
- **Suggested fix:** Default paths relative to the repo root (`../hf_models/...`, matching `decision_main.rs` and `run_decision.sh`) with `GROUT_NEMO_MODEL` / `GROUT_NEMO_REF` env var overrides, and remove the dead statement in `weights.rs`.
