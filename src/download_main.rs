//! `grout-download`: fetch a model repository from the Hugging Face Hub.
//!
//! Plain HTTPS against the Hub's public endpoints, no Python and no Xet
//! client: `GET /api/models/<repo>/revision/<rev>?blobs=true` lists the
//! files (size, git blob id, and sha256 for LFS/Xet files), and
//! `GET /<repo>/resolve/<commit>/<path>` serves each file. For Xet-backed
//! files that URL redirects to a CDN "xet-bridge" that reassembles the file
//! and honours `Range`, so one stream per file resumes and saturates a
//! 1 Gbit/s link; large files are sha256-checked while they stream.
//!
//! Files go either into `--local-dir` (the layout `hf download --local-dir`
//! makes, including its `.cache/huggingface/download/*.metadata` records, so
//! the two tools recognise each other's downloads) or, by default, into the
//! shared Hugging Face cache (`~/.cache/huggingface/hub`), which
//! `grout --model <org>/<name>` reads.

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{IsTerminal, Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// Compiled in directly rather than through the `grout` library, so this
// binary does not link the inference engine (cutile, cudarc, tokenizers).
#[path = "hf_cache.rs"]
#[allow(dead_code)]
mod hf_cache;

/// Files grout reads: config/tokenizer/index JSON, the chat template and
/// the safetensors shards (including the optional `mtp.safetensors`).
const DEFAULT_INCLUDE: &[&str] = &["*.json", "*.jinja", "*.safetensors", "*.txt"];

#[derive(Parser, Debug)]
#[command(version, about = "Download a model repository from the Hugging Face Hub")]
struct Args {
    /// Repository id.
    #[arg(default_value = hf_cache::DEFAULT_REPO)]
    repo: String,

    /// Put the files in this directory (as `hf download --local-dir` does)
    /// instead of the Hugging Face cache.
    #[arg(long)]
    local_dir: Option<PathBuf>,

    /// Branch, tag or commit.
    #[arg(long, default_value = "main")]
    revision: String,

    /// Only files matching these globs (`*`, `?`; `*` also matches `/`).
    /// Default: *.json *.jinja *.safetensors *.txt.
    #[arg(long, num_args = 1..)]
    include: Vec<String>,

    /// Skip files matching these globs, e.g. `--exclude mtp.safetensors`.
    #[arg(long, num_args = 1..)]
    exclude: Vec<String>,

    /// Re-hash files that are already present instead of trusting their
    /// size and recorded etag.
    #[arg(long)]
    verify: bool,

    /// List what would be downloaded and exit.
    #[arg(long)]
    dry_run: bool,

    /// Retries per file after network errors (each resumes where the last
    /// attempt stopped).
    #[arg(long, default_value_t = 8)]
    retries: u32,
}

#[derive(Deserialize)]
struct ModelInfo {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    sha256: String,
    size: u64,
}

struct Entry {
    path: String,
    size: u64,
    /// What `huggingface_hub` calls the etag: the sha256 for LFS/Xet files,
    /// the git blob id otherwise. Names the blob in the cache layout.
    etag: String,
    sha256: Option<String>,
}

/// Where one file lives on disk.
struct Target {
    /// The finished file (cache: the blob).
    dest: PathBuf,
    /// Partial download, renamed to `dest` once complete and verified.
    part: PathBuf,
    /// `--local-dir`: hf's metadata record (commit, etag, timestamp).
    meta: Option<PathBuf>,
    /// Cache: the snapshot symlink pointing at `dest`.
    link: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let endpoint = endpoint.trim_end_matches('/');
    let token = hf_token();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .user_agent(format!("grout/{}", env!("CARGO_PKG_VERSION")))
        // The token goes to the Hub only, not to the CDN it redirects to.
        .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into();
    let get = |url: &str| {
        let mut req = agent.get(url);
        if let Some(t) = &token {
            req = req.header("Authorization", format!("Bearer {t}"));
        }
        req
    };

    let cache_repo = match &args.local_dir {
        Some(_) => None,
        None => Some(hf_cache::repo_cache_dir(
            &hf_cache::hub_cache_dir().ok_or_else(|| anyhow!("no HOME; pass --local-dir"))?,
            &args.repo,
        )),
    };

    // List the repository at the requested revision.
    let info_url = format!("{endpoint}/api/models/{}/revision/{}?blobs=true", args.repo, encode(&args.revision, false));
    let info: ModelInfo = match get(&info_url).call() {
        Ok(mut resp) => {
            let text = resp.body_mut().with_config().limit(64 << 20).read_to_string()?;
            serde_json::from_str(&text).context("failed to parse the Hub's file listing")?
        }
        Err(e) => {
            // Offline: fall back to what is already on disk.
            if cache_repo.is_some()
                && let Some(snap) = hf_cache::cached_snapshot(&args.repo, &args.revision)
            {
                eprintln!("warning: cannot reach {endpoint} ({e}); using the cached snapshot");
                println!("{}", snap.display());
                return Ok(());
            }
            return Err(explain(e, &args.repo, token.is_some())).context(format!("GET {info_url}"));
        }
    };

    let include: Vec<&str> = if args.include.is_empty() {
        DEFAULT_INCLUDE.to_vec()
    } else {
        args.include.iter().map(String::as_str).collect()
    };
    let mut entries: Vec<Entry> = info
        .siblings
        .into_iter()
        .filter(|s| include.iter().any(|p| glob(p, &s.rfilename)))
        .filter(|s| !args.exclude.iter().any(|p| glob(p, &s.rfilename)))
        .filter_map(|s| {
            let (size, sha256) = match s.lfs {
                Some(l) => (l.size, Some(l.sha256)),
                None => (s.size?, None),
            };
            let etag = sha256.clone().or(s.blob_id)?;
            Some(Entry { path: s.rfilename, size, etag, sha256 })
        })
        .collect();
    if entries.is_empty() {
        bail!("no files in {}@{} match {:?}", args.repo, args.revision, include);
    }
    entries.sort_by_key(|e| e.size); // small files first: config errors show up early
    let commit = info.sha;

    let root = match (&args.local_dir, &cache_repo) {
        (Some(d), _) => d.clone(),
        (None, Some(r)) => r.join("snapshots").join(&commit),
        _ => unreachable!(),
    };
    let targets: Vec<Target> = entries
        .iter()
        .map(|e| match (&args.local_dir, &cache_repo) {
            (Some(dir), _) => {
                let dl = dir.join(".cache/huggingface/download");
                Target {
                    dest: dir.join(&e.path),
                    part: dl.join(format!("{}.{}.incomplete", e.path, e.etag)),
                    meta: Some(dl.join(format!("{}.metadata", e.path))),
                    link: None,
                }
            }
            (None, Some(repo_dir)) => {
                let blob = repo_dir.join("blobs").join(&e.etag);
                Target {
                    part: blob.with_extension("incomplete"),
                    dest: blob,
                    meta: None,
                    link: Some(root.join(&e.path)),
                }
            }
            _ => unreachable!(),
        })
        .collect();

    // Decide what is already there.
    let mut todo = Vec::new();
    for (e, t) in entries.iter().zip(&targets) {
        if is_present(e, t, args.verify)? {
            if !args.dry_run {
                finish(e, t, &commit)?;
            }
        } else {
            todo.push((e, t));
        }
    }
    let total: u64 = todo.iter().map(|(e, _)| e.size).sum();
    let partial: u64 = todo.iter().map(|(_, t)| fs::metadata(&t.part).map(|m| m.len()).unwrap_or(0)).sum();
    eprintln!(
        "{}@{} ({}): {} files, {} to download ({} files{})",
        args.repo,
        args.revision,
        &commit[..12],
        entries.len(),
        human(total.saturating_sub(partial)),
        todo.len(),
        if partial > 0 { format!(", resuming {}", human(partial)) } else { String::new() }
    );
    if args.dry_run {
        for (e, _) in &todo {
            println!("{:>12}  {}", human(e.size), e.path);
        }
        return Ok(());
    }
    if !todo.is_empty() {
        let probe = root.ancestors().find(|p| p.exists()).unwrap_or(Path::new("."));
        if let Some(free) = free_bytes(probe)
            && free < total.saturating_sub(partial)
        {
            bail!("{} needs {} but only {} is free", probe.display(), human(total - partial), human(free));
        }
    }

    let t0 = Instant::now();
    for (e, t) in &todo {
        let url = format!("{endpoint}/{}/resolve/{commit}/{}", args.repo, encode(&e.path, true));
        download(&get, &url, e, t, args.retries).with_context(|| format!("downloading {}", e.path))?;
        finish(e, t, &commit)?;
    }
    if let Some(repo_dir) = &cache_repo
        && args.revision != commit
    {
        let refs = repo_dir.join("refs").join(&args.revision);
        fs::create_dir_all(refs.parent().unwrap())?;
        fs::write(&refs, &commit)?;
    }
    if total > 0 {
        let secs = t0.elapsed().as_secs_f64();
        eprintln!("downloaded {} in {secs:.0}s ({:.0} MB/s)", human(total - partial), (total - partial) as f64 / secs / 1e6);
    }
    println!("{}", root.display());
    Ok(())
}

/// `HF_TOKEN`, else the token file `hf auth login` writes.
fn hf_token() -> Option<String> {
    let env = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN")).ok();
    let path = std::env::var_os("HF_TOKEN_PATH")
        .map(PathBuf::from)
        .or_else(|| hf_cache::hf_home().map(|h| h.join("token")));
    env.or_else(|| fs::read_to_string(path?).ok())
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn explain(e: ureq::Error, repo: &str, have_token: bool) -> anyhow::Error {
    match e {
        ureq::Error::StatusCode(401) if !have_token => anyhow!(
            "{repo} is private or gated (HTTP 401); set HF_TOKEN or run `hf auth login`, \
             after accepting its terms at https://huggingface.co/{repo}"
        ),
        ureq::Error::StatusCode(401 | 403) => anyhow!(
            "access to {repo} denied (HTTP {}); accept its terms at https://huggingface.co/{repo} \
             and check that the token can read it",
            if let ureq::Error::StatusCode(c) = e { c } else { 0 }
        ),
        ureq::Error::StatusCode(404) => anyhow!("{repo} or that revision does not exist (HTTP 404)"),
        e => anyhow!(e),
    }
}

/// Whether `t.dest` already holds `e`. LFS files are hashed when there is no
/// matching record (or with `--verify`); small files are just fetched again.
fn is_present(e: &Entry, t: &Target, verify: bool) -> Result<bool> {
    let Ok(md) = fs::metadata(&t.dest) else { return Ok(false) };
    if md.len() != e.size {
        return Ok(false);
    }
    let recorded = match &t.meta {
        // The cache names blobs by etag, so a blob of the right size is it.
        None => true,
        Some(meta) => fs::read_to_string(meta).is_ok_and(|m| {
            let mut lines = m.lines();
            let (_c, etag, ts) = (lines.next(), lines.next(), lines.next());
            let ts: f64 = ts.and_then(|t| t.parse().ok()).unwrap_or(0.0);
            let mtime = md.modified().ok().and_then(|m| m.duration_since(UNIX_EPOCH).ok());
            etag == Some(e.etag.as_str()) && mtime.is_some_and(|m| m.as_secs_f64() <= ts + 1.0)
        }),
    };
    match &e.sha256 {
        Some(sha) if verify || !recorded => {
            eprint!("checking {} ... ", e.path);
            let ok = sha256_file(&t.dest, e.size)? == *sha;
            eprintln!("{}", if ok { "ok" } else { "mismatch, downloading again" });
            Ok(ok)
        }
        Some(_) => Ok(true),
        None => Ok(recorded && !verify),
    }
}

/// Records a completed file: hf's metadata (`--local-dir`) or the snapshot
/// symlink (cache).
fn finish(e: &Entry, t: &Target, commit: &str) -> Result<()> {
    if let Some(meta) = &t.meta {
        fs::create_dir_all(meta.parent().unwrap())?;
        let ts = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
        fs::write(meta, format!("{commit}\n{}\n{ts}\n", e.etag))?;
    }
    if let Some(link) = &t.link {
        fs::create_dir_all(link.parent().unwrap())?;
        // snapshots/<commit>/<path> -> ../../blobs/<etag>, one more `..` per directory in <path>.
        let depth = e.path.matches('/').count() + 2;
        let rel = PathBuf::from("../".repeat(depth)).join("blobs").join(&e.etag);
        let _ = fs::remove_file(link);
        std::os::unix::fs::symlink(&rel, link).with_context(|| format!("symlink {}", link.display()))?;
    }
    Ok(())
}

fn download(
    get: &dyn Fn(&str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    url: &str,
    e: &Entry,
    t: &Target,
    retries: u32,
) -> Result<()> {
    fs::create_dir_all(t.part.parent().unwrap())?;
    fs::create_dir_all(t.dest.parent().unwrap())?;
    let mut file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&t.part)?;
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        bail!("{} is locked by another download", t.part.display());
    }
    let mut have = file.metadata()?.len();
    if have > e.size {
        file.set_len(0)?;
        have = 0;
    }
    // Hash the part we already have, so the check covers the whole file.
    let mut hasher = Sha256::new();
    if e.sha256.is_some() && have > 0 {
        hash_reader(&mut (&file).take(have), &mut hasher)?;
    }

    let bar = progress_bar(e, have);
    let mut failures = 0;
    let mut buf = vec![0u8; 1 << 20];
    while have < e.size {
        let mut req = get(url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        let result = (|| -> Result<(), (anyhow::Error, bool)> {
            let resp = req.call().map_err(|err| {
                let fatal = matches!(err, ureq::Error::StatusCode(c) if (400..500).contains(&c) && c != 429);
                (anyhow!(err), fatal)
            })?;
            if have > 0 && resp.status() != 206 {
                // The server ignored the range: start over.
                have = 0;
                hasher = Sha256::new();
                file.set_len(0).map_err(|e| (e.into(), true))?;
                bar.set_position(0);
            }
            file.seek(SeekFrom::Start(have)).map_err(|e| (e.into(), true))?;
            let mut body = resp.into_body().into_reader();
            loop {
                let n = match body.read(&mut buf) {
                    Ok(0) => return Ok(()),
                    Ok(n) => n,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err((err.into(), false)),
                };
                file.write_all(&buf[..n]).map_err(|e| (e.into(), true))?;
                if e.sha256.is_some() {
                    hasher.update(&buf[..n]);
                }
                have += n as u64;
                bar.set_position(have);
            }
        })();
        match result {
            Ok(()) if have >= e.size => break,
            Ok(()) => failures += 1, // connection closed early; resume
            Err((err, true)) => return Err(err),
            Err((err, false)) => {
                failures += 1;
                bar.suspend(|| eprintln!("{}: {err:#}; resuming at {}", e.path, human(have)));
            }
        }
        if failures > retries {
            bail!("giving up after {retries} retries");
        }
        std::thread::sleep(Duration::from_millis(500 << failures.min(5)));
    }
    bar.finish_and_clear();
    if have != e.size {
        bail!("got {have} bytes, expected {}", e.size);
    }
    if let Some(sha) = &e.sha256 {
        let got = hex(&hasher.finalize());
        if got != *sha {
            drop(file);
            let _ = fs::remove_file(&t.part);
            bail!("sha256 mismatch (got {got}, expected {sha}); the partial file was removed, run again");
        }
    }
    file.sync_all()?;
    fs::rename(&t.part, &t.dest)?;
    if !std::io::stderr().is_terminal() || bar.is_hidden() {
        eprintln!("{:>10}  {}", human(e.size), e.path);
    }
    Ok(())
}

fn progress_bar(e: &Entry, have: u64) -> ProgressBar {
    if e.size < (8 << 20) || !std::io::stderr().is_terminal() {
        return ProgressBar::hidden();
    }
    let bar = ProgressBar::new(e.size).with_position(have).with_message(e.path.clone());
    bar.set_style(
        ProgressStyle::with_template("{msg} [{bar:30}] {bytes}/{total_bytes} {binary_bytes_per_sec} eta {eta}")
            .unwrap()
            .progress_chars("=> "),
    );
    bar.reset_eta();
    bar
}

fn hash_reader(r: &mut impl Read, hasher: &mut Sha256) -> Result<()> {
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match r.read(&mut buf)? {
            0 => return Ok(()),
            n => hasher.update(&buf[..n]),
        }
    }
}

fn sha256_file(path: &Path, size: u64) -> Result<String> {
    let mut hasher = Sha256::new();
    hash_reader(&mut File::open(path)?.take(size), &mut hasher)?;
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn human(n: u64) -> String {
    let n = n as f64;
    match n {
        _ if n >= 1e9 => format!("{:.1} GB", n / 1e9),
        _ if n >= 1e6 => format!("{:.1} MB", n / 1e6),
        _ if n >= 1e3 => format!("{:.1} kB", n / 1e3),
        _ => format!("{n} B"),
    }
}

/// Percent-encodes a URL path (keeping `/` when `keep_slash`).
fn encode(s: &str, keep_slash: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b'/' if keep_slash => out.push('/'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// fnmatch-style glob with `*` and `?` (both match `/`, as in `hf download --include`).
fn glob(pat: &str, s: &str) -> bool {
    let (p, s) = (pat.as_bytes(), s.as_bytes());
    let (mut pi, mut si, mut star, mut mark) = (0, 0, None, 0);
    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            mark = si;
            pi += 1;
        } else if let Some(st) = star {
            pi = st + 1;
            mark += 1;
            si = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

fn free_bytes(path: &Path) -> Option<u64> {
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut st) } == 0).then(|| st.f_bavail as u64 * st.f_frsize as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        assert!(glob("*.json", "config.json"));
        assert!(glob("*.json", "sub/dir/x.json"));
        assert!(glob("model-*.safetensors", "model-00001-of-00001.safetensors"));
        assert!(!glob("*.json", "tokenizer.model"));
        assert!(glob("mtp.safetensors", "mtp.safetensors"));
        assert!(!glob("mtp.safetensors", "xmtp.safetensors"));
        assert!(glob("?a*", "bab"));
    }
}
