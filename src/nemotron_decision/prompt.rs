//! Port of the checkpoint's `decision_utils.prepare_decisions` (Nemotron-3.5-Decision remote code) plus the
//! transformers `apply_chat_template(..., sanitize_control_tokens=True)` tokenization it relies on.
//!
//! Semantics (see REFERENCE.md "Prompt preparation and answers"):
//! - Request validation mirrors `_questions` (same checks, same order, same error texts).
//! - With `state_end_token_id` (101 for this checkpoint) the state is rendered on its own
//!   (`decision_part="state"`, content `json.dumps({"state": state})[:-1]`), token 101 is appended, and each
//!   question is rendered separately (`decision_part="question"`, content `", " + json.dumps({question, options})[1:]`).
//!   Without it, each question renders `json.dumps({state, question, options})` with `decision_part="full"`.
//! - Control tokens in the content (all special added tokens plus `chat_control_tokens` from
//!   `tokenizer_config.json`) are encoded as plain text: the content is marked as upstream does
//!   (U+F0000 token U+F0001, after deleting any U+F0000/U+F0001 the request contained), the template is rendered,
//!   and the rendered text is encoded piecewise like `encode_marked_chat`.
//! - Accuracy layout (`state_sees_own_question`): one read per question, positions `0..len`, one endpoint
//!   `len` (exclusive) whose readout row is `len - 1` (token 100).
//! - Throughput layouts (`state_sees_no_questions`, `state_sees_all_questions`): one read with the state once and
//!   every question block appended; question positions restart at `state_length`.

use super::pyjson;
use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::{Model, Normalizer, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer};

/// Private-use markers that transformers wraps around user-supplied control tokens.
pub const CONTROL_TOKEN_START: char = '\u{F0000}';
pub const CONTROL_TOKEN_END: char = '\u{F0001}';
/// `decision_utils.prepare_inputs` passes the backbone's position limit.
pub const MAX_POSITIONS: usize = 262144;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    Choice,
    Score,
    Noul,
}

impl QuestionType {
    pub fn as_str(self) -> &'static str {
        match self {
            QuestionType::Choice => "choice",
            QuestionType::Score => "score",
            QuestionType::Noul => "noul",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "choice" => Some(Self::Choice),
            "score" => Some(Self::Score),
            "noul" => Some(Self::Noul),
            _ => None,
        }
    }
    /// Index in transformers `Question.questions_types` = ("noul", "choice", "score").
    pub fn type_id(self) -> usize {
        match self {
            QuestionType::Noul => 0,
            QuestionType::Choice => 1,
            QuestionType::Score => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// Accuracy mode (checkpoint default): one fully bidirectional read per question.
    #[default]
    StateSeesOwnQuestion,
    /// Throughput mode: one read; the state sees only itself, each question sees the state + itself.
    StateSeesNoQuestions,
    /// One read; the state sees every question, each question sees the state + itself.
    StateSeesAllQuestions,
}

impl Layout {
    pub fn as_str(self) -> &'static str {
        match self {
            Layout::StateSeesOwnQuestion => "state_sees_own_question",
            Layout::StateSeesNoQuestions => "state_sees_no_questions",
            Layout::StateSeesAllQuestions => "state_sees_all_questions",
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "state_sees_own_question" => Ok(Self::StateSeesOwnQuestion),
            "state_sees_no_questions" => Ok(Self::StateSeesNoQuestions),
            "state_sees_all_questions" => Ok(Self::StateSeesAllQuestions),
            _ => bail!(
                "decision_attention_layout must be state_sees_own_question, state_sees_no_questions, or \
                 state_sees_all_questions"
            ),
        }
    }
    pub fn shared(self) -> bool {
        self != Layout::StateSeesOwnQuestion
    }
}

/// Upstream `marks` entry: the exclusive end of a question's tokens (the readout token is at `endpoint - 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Endpoint(pub usize);

/// Row of the sequence whose final hidden state is read (`endpoint - 1`; `ids[row] == readout_token_id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ReadoutRow(pub usize);

impl Endpoint {
    pub fn readout_row(self) -> ReadoutRow {
        assert!(self.0 > 0, "endpoint 0 has no readout row");
        ReadoutRow(self.0 - 1)
    }
}

/// Block attention layout of a shared-state read (None for accuracy reads, which are fully bidirectional).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskLayout {
    pub decision_attention_layout: Layout,
    /// Tokens `0..state_length` are the state (including the trailing separator token).
    pub state_length: usize,
    /// `[start, end)` of each question block, in question order; `end` is that question's endpoint.
    pub question_blocks: Vec<(usize, usize)>,
    /// True for `state_sees_all_questions`.
    pub state_reads_questions: bool,
}

impl MaskLayout {
    /// Whether query row `q` may attend to key column `k` (upstream `packed_attention_layout`).
    pub fn allowed(&self, q: usize, k: usize) -> bool {
        if k < self.state_length {
            return true;
        }
        if q < self.state_length {
            return self.state_reads_questions;
        }
        self.question_blocks.iter().any(|&(s, e)| (s..e).contains(&q) && (s..e).contains(&k))
    }

    /// Number of `(q, k)` pairs with [`allowed`](Self::allowed)`(q, k)` in a read of `len` tokens: every row sees
    /// the state (`len · S`), the state rows see the question tokens in `state_sees_all_questions`
    /// (`S · (len − S)`), and each question block sees itself (`Σ Q_i²`; blocks are disjoint and start at or after
    /// `S`). This is the attention work of the block-masked read, up to the kernel skipping whole masked tiles.
    pub fn allowed_pairs(&self, len: usize) -> u128 {
        let (t, st) = (len as u128, self.state_length.min(len) as u128);
        let mut pairs = t * st;
        if self.state_reads_questions {
            pairs += st * (t - st);
        }
        for &(s, e) in &self.question_blocks {
            let q = (e.min(len).saturating_sub(s.max(self.state_length))) as u128;
            pairs += q * q;
        }
        pairs
    }
}

/// What request-cost limits need to know about a read, before its token buffers are built
/// (see [`Preparer::prepare_checked`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadShape {
    /// Tokens in the read.
    pub len: usize,
    /// Name of the read's first question (for error messages).
    pub first_question: String,
    /// Block layout of a shared-state read (None: fully bidirectional).
    pub mask: Option<MaskLayout>,
}

impl ReadShape {
    /// Attention token pairs the read computes: `len²` for a bidirectional read, the allowed pairs of a masked one.
    pub fn attention_pairs(&self) -> u128 {
        match &self.mask {
            None => (self.len as u128).pow(2),
            Some(m) => m.allowed_pairs(self.len),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedQuestion {
    /// Index of this question within its read.
    pub index: usize,
    pub name: String,
    #[serde(rename = "type")]
    pub kind: QuestionType,
    /// Option names in template order: choice keys, score levels "0".."n-1", or noul ["false", "true"].
    pub options: Vec<String>,
    /// Option descriptions (arbitrary JSON values), parallel to `options` (score legend values).
    pub descriptions: Vec<Value>,
    /// Single-token codes ("A", "B", ...), parallel to `options`.
    pub labels: Vec<String>,
    /// Token ids of `labels`: the lm_head rows read at this question's readout row.
    pub label_ids: Vec<u32>,
    pub temperature: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedRead {
    pub ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub endpoints: Vec<Endpoint>,
    pub readout_rows: Vec<ReadoutRow>,
    pub mask: Option<MaskLayout>,
    pub questions: Vec<PreparedQuestion>,
}

impl PreparedRead {
    pub fn shape(&self) -> ReadShape {
        ReadShape {
            len: self.ids.len(),
            first_question: self.questions.first().map_or_else(String::new, |q| q.name.clone()),
            mask: self.mask.clone(),
        }
    }
}

/// The hosted decision API body (`POST /api/v1/decisions` / `/v1/systemone`): `{model, state, questions}`
/// (+ System One's `assets`, which must be empty for this text-only checkpoint). `model` is the serving layer's
/// business; [`DecisionRequest::prepare_value`] drops it before preparation, as the hosted services do.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub state: Value,
    pub questions: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assets: Option<Value>,
    /// Any other field: upstream rejects them ("Unsupported request fields").
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl DecisionRequest {
    /// The `request` dict that `prepare_decisions` sees: everything but `model`.
    pub fn prepare_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("state".into(), self.state.clone());
        m.insert("questions".into(), self.questions.clone());
        if let Some(a) = &self.assets {
            m.insert("assets".into(), a.clone());
        }
        for (k, v) in &self.extra {
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }
}

/// `decision.json` + `decision_template.jinja` + `tokenizer_config.json` `chat_control_tokens`.
#[derive(Clone, Debug)]
pub struct DecisionSettings {
    pub labels: HashMap<QuestionType, Vec<String>>,
    pub temperature: HashMap<QuestionType, f32>,
    pub noul_options: Vec<String>,
    pub max_candidates_per_read: usize,
    pub max_questions: usize,
    pub max_input_tokens: usize,
    pub readout_token_id: u32,
    pub state_end_token_id: Option<u32>,
    pub decision_attention_layout: Layout,
    pub template: String,
    /// `tokenizer_config.json` `chat_control_tokens` (None: infer from the template text, as transformers does).
    pub chat_control_tokens: Option<Vec<String>>,
}

impl DecisionSettings {
    pub fn load(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("decision.json")).context("decision.json")?;
        let d: Value = serde_json::from_str(&raw)?;
        let template =
            std::fs::read_to_string(dir.join("decision_template.jinja")).context("decision_template.jinja")?;
        let tc: Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let chat_control_tokens = tc.get("chat_control_tokens").and_then(|v| {
            v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        });
        Self::from_json(&d, template, chat_control_tokens)
    }

    pub fn from_json(d: &Value, template: String, chat_control_tokens: Option<Vec<String>>) -> Result<Self> {
        let mut labels = HashMap::new();
        let mut temperature = HashMap::new();
        for kind in [QuestionType::Choice, QuestionType::Score, QuestionType::Noul] {
            let l: Vec<String> = d["labels"][kind.as_str()]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let mut seen = std::collections::HashSet::new();
            if l.is_empty() || !l.iter().all(|x| seen.insert(x.clone())) {
                bail!("Missing or duplicate labels for {}", kind.as_str());
            }
            labels.insert(kind, l);
            let t = d["temperature"][kind.as_str()].as_f64().unwrap_or(1.0);
            // Checked after the f32 conversion the answer path uses: 1e-50 or 1e300 pass upstream's f64 check but
            // become 0 / inf in f32 (and then NaN probabilities).
            let t32 = t as f32;
            if !t.is_finite() || t <= 0.0 || !t32.is_finite() || t32 <= 0.0 {
                bail!("Temperatures must be finite and positive");
            }
            temperature.insert(kind, t32);
        }
        let get_usize = |k: &str, def: usize| -> Result<usize> {
            match d.get(k) {
                None => Ok(def),
                Some(v) => match v.as_u64() {
                    Some(x) if x >= 1 => Ok(x as usize),
                    _ => bail!("{k} must be a positive integer"),
                },
            }
        };
        let noul_options: Vec<String> = match d.get("noul_options") {
            Some(v) => serde_json::from_value(v.clone())?,
            None => vec!["false".into(), "true".into()],
        };
        if noul_options != ["false", "true"] {
            bail!("This checkpoint requires noul_options in false, true order");
        }
        let readout_token_id = d.get("readout_token_id").and_then(Value::as_u64).unwrap_or(100) as u32;
        let state_end_token_id = d.get("state_end_token_id").and_then(Value::as_u64).map(|x| x as u32);
        if state_end_token_id == Some(readout_token_id) {
            bail!("state_end_token_id must be a distinct nonnegative token ID or null");
        }
        let decision_attention_layout = match d.get("decision_attention_layout").and_then(Value::as_str) {
            Some(s) => Layout::parse(s)?,
            None => Layout::StateSeesOwnQuestion,
        };
        Ok(Self {
            labels,
            temperature,
            noul_options,
            max_candidates_per_read: get_usize("max_candidates_per_read", 1024)?,
            max_questions: get_usize("max_questions", 512)?,
            max_input_tokens: get_usize("max_input_tokens", 131072)?,
            readout_token_id,
            state_end_token_id,
            decision_attention_layout,
            template,
            chat_control_tokens,
        })
    }
}

/// A validated question (upstream `_questions` output).
#[derive(Clone, Debug)]
struct ParsedQuestion {
    name: String,
    kind: QuestionType,
    instructions: Value,
    options: Vec<String>,
    descriptions: Vec<Value>,
    labels: Vec<String>,
}

/// Checkpoint tokenizer + decision settings: turns requests into prepared reads.
pub struct Preparer {
    tok: Tokenizer,
    pub settings: DecisionSettings,
    env: minijinja::Environment<'static>,
    /// Leftmost-longest automaton over the non-empty control tokens (None if there are none). Upstream's regex is
    /// the alternation of the tokens longest first, so at the leftmost position where any token matches it takes
    /// the longest one; leftmost-longest Aho-Corasick picks the same match. Matches start and end on char
    /// boundaries because the tokens are valid UTF-8.
    control_ac: Option<AhoCorasick>,
    /// All added tokens, longest first (`encode_marked_chat` splits on markers around any added token).
    added_tokens: Vec<String>,
    /// No added token contains a marker character: a marked token is then exactly the text between a start marker
    /// and the next end marker, so `encode_marked_chat` can look it up instead of scanning `added_tokens`.
    added_marker_free: bool,
    /// Longest added token, in bytes.
    max_added_len: usize,
    added_ids: HashMap<String, u32>,
    newline_ids: Vec<u32>,
    label_ids: HashMap<QuestionType, std::result::Result<Vec<u32>, String>>,
}

impl Preparer {
    /// Load `tokenizer.json`, `tokenizer_config.json`, `decision.json` and `decision_template.jinja` from `dir`.
    pub fn load(dir: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("loading {}: {e}", dir.join("tokenizer.json").display()))?;
        Self::new(tok, DecisionSettings::load(dir)?)
    }

    pub fn new(tok: Tokenizer, settings: DecisionSettings) -> Result<Self> {
        let mut env = minijinja::Environment::new();
        // transformers compiles chat templates with trim_blocks and lstrip_blocks.
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| anyhow!("jinja syntax: {e}"))?,
        );
        env.add_template_owned("decision", settings.template.clone())
            .map_err(|e| anyhow!("decision_template.jinja: {e}"))?;
        let decoder = tok.get_added_tokens_decoder();
        let mut added: Vec<(u32, tokenizers::AddedToken)> = decoder.into_iter().collect();
        added.sort_by_key(|(id, _)| *id);
        let added_ids: HashMap<String, u32> = added.iter().map(|(id, t)| (t.content.clone(), *id)).collect();
        let control: Vec<String> = match &settings.chat_control_tokens {
            Some(list) => added
                .iter()
                .filter(|(_, t)| t.special || list.contains(&t.content))
                .map(|(_, t)| t.content.clone())
                .collect(),
            None => added
                .iter()
                .filter(|(_, t)| {
                    t.special
                        || (settings.template.contains(t.content.as_str())
                            && !t.content.chars().all(char::is_whitespace))
                })
                .map(|(_, t)| t.content.clone())
                .collect(),
        };
        let longest_first = |mut v: Vec<String>| {
            // Python's sorted() is stable: equal lengths keep added-token order.
            v.sort_by_key(|s| std::cmp::Reverse(s.len()));
            v
        };
        // Control tokens sorted longest first (upstream `_get_control_token_patterns`).
        let control_tokens = longest_first(control);
        let added_tokens = longest_first(added.iter().map(|(_, t)| t.content.clone()).collect());
        // Empty tokens never match (as before; a tokenizer has none).
        let nonempty: Vec<&str> = control_tokens.iter().map(String::as_str).filter(|t| !t.is_empty()).collect();
        let control_ac = if nonempty.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(&nonempty)
                    .map_err(|e| anyhow!("control-token automaton: {e}"))?,
            )
        };
        let added_marker_free = !added_tokens.iter().any(|t| t.contains([CONTROL_TOKEN_START, CONTROL_TOKEN_END]));
        let max_added_len = added_tokens.iter().map(String::len).max().unwrap_or(0);
        let mut p = Self {
            tok,
            settings,
            env,
            control_ac,
            added_tokens,
            added_marker_free,
            max_added_len,
            added_ids,
            newline_ids: Vec::new(),
            label_ids: HashMap::new(),
        };
        p.newline_ids = p.encode("\n")?;
        for kind in [QuestionType::Choice, QuestionType::Score, QuestionType::Noul] {
            let r = p.single_token_ids(&p.settings.labels[&kind].clone());
            p.label_ids.insert(kind, r);
        }
        Ok(p)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// `tokenizer.encode(text, add_special_tokens=False)`: the full pipeline, added tokens matched.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode_fast(text, false).map_err(|e| anyhow!("tokenize: {e}"))?.get_ids().to_vec())
    }

    /// transformers `_encode_without_added_tokens`: normalizer, pre-tokenizer and model only (no added-token
    /// matching, special or not).
    pub fn encode_without_added_tokens(&self, text: &str) -> Result<Vec<u32>> {
        let mut pts = match self.tok.get_normalizer() {
            Some(n) => {
                let mut ns = tokenizers::NormalizedString::from(text);
                n.normalize(&mut ns).map_err(|e| anyhow!("normalize: {e}"))?;
                PreTokenizedString::from(ns.get())
            }
            None => PreTokenizedString::from(text),
        };
        if let Some(pt) = self.tok.get_pre_tokenizer() {
            pt.pre_tokenize(&mut pts).map_err(|e| anyhow!("pre_tokenize: {e}"))?;
        }
        let mut ids = Vec::new();
        for (split, _, _) in pts.get_splits(OffsetReferential::Original, OffsetType::None) {
            for t in self.tok.get_model().tokenize(split).map_err(|e| anyhow!("tokenize: {e}"))? {
                ids.push(t.id);
            }
        }
        Ok(ids)
    }

    /// Upstream `label_token_ids`: each label must encode to one token, not `<unk>`, all distinct.
    fn single_token_ids(&self, labels: &[String]) -> std::result::Result<Vec<u32>, String> {
        let unk = self.tok.token_to_id("<unk>");
        let mut ids = Vec::new();
        for l in labels {
            let t = self.encode(l).map_err(|e| e.to_string())?;
            if t.len() == 1 && Some(t[0]) != unk {
                ids.push(t[0]);
            }
        }
        let distinct: std::collections::HashSet<u32> = ids.iter().copied().collect();
        if distinct.len() != labels.len() {
            return Err(format!(
                "The labels {} are not distinct single tokens for this model.",
                pyjson::py_list_repr(labels.iter().map(String::as_str))
            ));
        }
        Ok(ids)
    }

    fn label_token_ids(&self, kind: QuestionType, n: usize) -> Result<Vec<u32>> {
        // Prefix of the full label list: the validity of the prefix is checked on the prefix itself.
        let labels = &self.settings.labels[&kind][..n];
        match &self.label_ids[&kind] {
            Ok(ids) => Ok(ids[..n].to_vec()),
            Err(_) => self.single_token_ids(labels).map_err(|e| anyhow!(e)),
        }
    }

    /// `mark_control_tokens` on one string: drop stray markers, then wrap each control token (leftmost, longest).
    /// Borrows `s` when there is nothing to change (no markers, no control tokens).
    pub fn mark_control_tokens<'a>(&self, s: &'a str) -> Cow<'a, str> {
        let s: Cow<'a, str> = if s.contains([CONTROL_TOKEN_START, CONTROL_TOKEN_END]) {
            Cow::Owned(s.chars().filter(|&c| c != CONTROL_TOKEN_START && c != CONTROL_TOKEN_END).collect())
        } else {
            Cow::Borrowed(s)
        };
        let Some(ac) = &self.control_ac else { return s };
        let mut matches = ac.find_iter(s.as_ref()).peekable();
        if matches.peek().is_none() {
            return s;
        }
        let mut out = String::with_capacity(s.len() + 64);
        let mut last = 0;
        for m in matches {
            out.push_str(&s[last..m.start()]);
            out.push(CONTROL_TOKEN_START);
            out.push_str(&s[m.start()..m.end()]);
            out.push(CONTROL_TOKEN_END);
            last = m.end();
        }
        out.push_str(&s[last..]);
        Cow::Owned(out)
    }

    /// The marked added token right after a start marker at byte `after` (upstream `markers_re` first branch:
    /// the first token, longest first, that is followed by an end marker), or None for a lone marker.
    fn marked_token_at<'c>(&self, chat: &'c str, after: usize) -> Option<&'c str> {
        if !self.added_marker_free {
            return self
                .added_tokens
                .iter()
                .find(|t| chat[after..].starts_with(t.as_str()) && chat[after + t.len()..].starts_with(CONTROL_TOKEN_END))
                .map(|t| &chat[after..after + t.len()]);
        }
        // A marker-free token followed by the end marker ends at the first end marker after `after`, so the only
        // candidate is the text up to it, which must lie within the longest token's length.
        let mut end = [0u8; 4];
        let end = CONTROL_TOKEN_END.encode_utf8(&mut end).as_bytes();
        let window = &chat.as_bytes()[after..(after + self.max_added_len + end.len()).min(chat.len())];
        let len = window.windows(end.len()).position(|w| w == end)?;
        let t = &chat[after..after + len];
        self.added_ids.contains_key(t).then_some(t)
    }

    /// `encode_marked_chat`: split at markers; marked control tokens are encoded as plain text.
    pub fn encode_marked_chat(&self, chat: &str) -> Result<Vec<u32>> {
        let markers = [CONTROL_TOKEN_START, CONTROL_TOKEN_END];
        let Some(first) = chat.find(markers) else {
            // `markers_re.split` gives the whole chat as the only piece.
            return self.encode(chat);
        };
        // pieces = [text, marked token | None, text, ...] like `markers_re.split(chat)`.
        let mut pieces: Vec<Option<&str>> = Vec::new();
        let mut text_start = 0;
        let mut next = Some(first);
        while let Some(i) = next {
            let c = chat[i..].chars().next().unwrap();
            let after = i + c.len_utf8();
            pieces.push(Some(&chat[text_start..i]));
            let resume = match (c == CONTROL_TOKEN_START).then(|| self.marked_token_at(chat, after)).flatten() {
                Some(t) => {
                    pieces.push(Some(t));
                    after + t.len() + CONTROL_TOKEN_END.len_utf8()
                }
                None => {
                    pieces.push(None);
                    after
                }
            };
            text_start = resume;
            next = chat[resume..].find(markers).map(|k| resume + k);
        }
        pieces.push(Some(&chat[text_start..]));

        let mut ids = self.encode(pieces[0].unwrap())?;
        for (k, piece) in pieces.iter().enumerate().skip(1) {
            let Some(piece) = piece else { continue };
            if piece.is_empty() {
                continue;
            }
            let as_text = k % 2 == 1;
            let piece_ids = self.encode_chat_piece(piece, as_text)?;
            if as_text {
                if let Some(id) = self.tok.token_to_id(piece) {
                    if piece_ids.contains(&id) {
                        bail!("Can't sanitize {}: the tokenizer produces it from plain text", pyjson::py_str_repr(piece));
                    }
                }
            }
            ids.extend(piece_ids);
        }
        Ok(ids)
    }

    fn encode_chat_piece(&self, piece: &str, as_text: bool) -> Result<Vec<u32>> {
        let enc = |s: &str| if as_text { self.encode_without_added_tokens(s) } else { self.encode(s) };
        let ids = enc(&format!("\n{piece}"))?;
        if ids.starts_with(&self.newline_ids) {
            return Ok(ids[self.newline_ids.len()..].to_vec());
        }
        enc(piece)
    }

    /// `_render_tokens`: render the decision template around `content` and tokenize with sanitized control tokens.
    pub fn render_tokens(&self, content: &str, part: &str) -> Result<Vec<u32>> {
        let marked = self.mark_control_tokens(content);
        let tmpl = self.env.get_template("decision").unwrap();
        let text = tmpl
            .render(minijinja::context! {
                decision_content => marked.as_ref(),
                decision_part => part,
                add_generation_prompt => false,
            })
            .map_err(|e| anyhow!("rendering decision_template.jinja: {e}"))?;
        self.encode_marked_chat(&text)
    }

    /// Upstream `_questions`: validate the request and list its questions in order.
    fn questions(&self, request: &Value) -> Result<Vec<ParsedQuestion>> {
        let Some(obj) = request.as_object().filter(|o| o.contains_key("state")) else {
            bail!("A decision request must contain state and questions");
        };
        let mut unknown: Vec<&str> =
            obj.keys().map(String::as_str).filter(|k| !["state", "questions", "assets"].contains(k)).collect();
        if !unknown.is_empty() {
            unknown.sort();
            bail!(
                "Unsupported request fields: {}; this checkpoint accepts text decisions",
                pyjson::py_list_repr(unknown)
            );
        }
        if let Some(a) = obj.get("assets") {
            if a.as_object().is_none_or(|m| !m.is_empty()) {
                bail!("assets must be an empty object; this checkpoint accepts text decisions");
            }
        }
        let max_q = self.settings.max_questions;
        let questions = match obj.get("questions").and_then(Value::as_object) {
            Some(q) if (1..=max_q).contains(&q.len()) => q,
            _ => bail!("questions must contain 1–{max_q} named questions"),
        };
        let mut out = Vec::new();
        for (name, question) in questions {
            let Some(question) = question.as_object().filter(|_| !name.is_empty()) else {
                bail!("Each question needs a nonempty string name and an object value");
            };
            let kind = question.get("type").and_then(Value::as_str).and_then(QuestionType::parse);
            let (Some(kind), true) = (kind, question.contains_key("instructions")) else {
                bail!("{name}: type must be choice, noul, or score, and instructions is required");
            };
            if question.keys().any(|k| !["type", "instructions", "criteria"].contains(&k.as_str())) {
                bail!("{name}: unsupported question fields");
            }
            let criteria = question.get("criteria").filter(|c| !c.is_null());
            let (options, descriptions): (Vec<String>, Vec<Value>) = match kind {
                QuestionType::Noul => {
                    let empty = Map::new();
                    let crit = match criteria {
                        None => &empty,
                        Some(Value::Object(m)) if m.keys().all(|k| k == "false" || k == "true") => m,
                        Some(_) => bail!("{name}: boolean criteria may only contain false and true"),
                    };
                    let get = |k: &str, def: &str| crit.get(k).cloned().unwrap_or_else(|| Value::String(def.into()));
                    (
                        self.settings.noul_options.clone(),
                        vec![get("false", "No, the condition does not hold."), get("true", "Yes, the condition holds.")],
                    )
                }
                QuestionType::Choice => match criteria {
                    Some(Value::Object(m)) if m.len() >= 2 && m.keys().all(|k| !k.is_empty()) => {
                        (m.keys().cloned().collect(), m.values().cloned().collect())
                    }
                    _ => bail!("{name}: criteria must contain at least two named choices"),
                },
                QuestionType::Score => match criteria {
                    Some(Value::Array(a)) if a.len() >= 2 => ((0..a.len()).map(|i| i.to_string()).collect(), a.clone()),
                    _ => bail!("{name}: criteria must contain at least two ordered levels"),
                },
            };
            let all_labels = &self.settings.labels[&kind];
            if options.len() > all_labels.len() {
                bail!("{name}: at most {} options are supported", all_labels.len());
            }
            out.push(ParsedQuestion {
                name: name.clone(),
                kind,
                instructions: question["instructions"].clone(),
                labels: all_labels[..options.len()].to_vec(),
                options,
                descriptions,
            });
        }
        Ok(out)
    }

    /// Port of `prepare_decisions(request, tokenizer, config, 262144, decision_attention_layout=layout)`.
    /// `request` is the `{state, questions[, assets]}` object (no `model`; see [`DecisionRequest`]).
    pub fn prepare(&self, request: &Value, layout: Option<Layout>) -> Result<Vec<PreparedRead>> {
        self.prepare_checked(request, layout, |_| Ok(()))
    }

    /// [`prepare`](Self::prepare) with a hook for serving limits: `check` sees the shape of every read (length,
    /// mask) after the state and the questions are tokenized (each once) and upstream's own checks passed, but
    /// before the per-read token buffers (one copy of the state per accuracy read) are built. An error from
    /// `check` is returned as is.
    pub fn prepare_checked(
        &self,
        request: &Value,
        layout: Option<Layout>,
        check: impl FnOnce(&[ReadShape]) -> Result<()>,
    ) -> Result<Vec<PreparedRead>> {
        let s = &self.settings;
        let layout = layout.unwrap_or(s.decision_attention_layout);
        let questions = self.questions(request)?;
        let shared = layout.shared();
        let readout = s.readout_token_id;
        let separator = s.state_end_token_id;
        let state = &request["state"];
        let mut state_ids = Vec::new();
        if let Some(sep) = separator {
            if !self.added_ids.values().any(|&id| id == sep) {
                bail!("state_end_token_id must identify an added tokenizer token distinct from the mask");
            }
            let mut content = String::from("{\"state\": ");
            pyjson::write_value(&mut content, state);
            state_ids = self.render_tokens(&content, "state")?;
            if state_ids.contains(&sep) || state_ids.contains(&readout) {
                bail!("The rendered state already contains a reserved mask or state_end_token_id");
            }
            state_ids.push(sep);
        } else if shared {
            bail!("{} requires state_end_token_id in decision.json", layout.as_str());
        }

        let limit = s.max_input_tokens.min(MAX_POSITIONS);
        let mut prompts = Vec::with_capacity(questions.len());
        let mut candidates = Vec::with_capacity(questions.len());
        for q in &questions {
            let options: Vec<Value> = q
                .labels
                .iter()
                .zip(&q.options)
                .zip(&q.descriptions)
                .map(|((code, label), meaning)| json!({"code": code, "label": label, "meaning": meaning}))
                .collect();
            let ids = match separator {
                None => {
                    let mut m = Map::new();
                    m.insert("state".into(), state.clone());
                    m.insert("question".into(), q.instructions.clone());
                    m.insert("options".into(), Value::Array(options));
                    self.render_tokens(&pyjson::dumps(&Value::Object(m)), "full")?
                }
                Some(sep) => {
                    let mut m = Map::new();
                    m.insert("question".into(), q.instructions.clone());
                    m.insert("options".into(), Value::Array(options));
                    let d = pyjson::dumps(&Value::Object(m));
                    let ids = self.render_tokens(&format!(", {}", &d[1..]), "question")?;
                    if ids.contains(&sep) {
                        bail!("The state separator must occur exactly once in the rendered prompt");
                    }
                    ids
                }
            };
            if ids.last() != Some(&readout) || ids.iter().filter(|&&t| t == readout).count() != 1 {
                bail!("The decision template must produce exactly one trailing trained mask");
            }
            let length = state_ids.len() + ids.len();
            if length > limit {
                bail!("{}: {length} tokens exceed max_input_tokens={limit}; input is not truncated", q.name);
            }
            prompts.push(ids);
            candidates.push(self.label_token_ids(q.kind, q.labels.len())?);
        }

        let make_question = |i: usize, q: &ParsedQuestion, label_ids: Vec<u32>| PreparedQuestion {
            index: i,
            name: q.name.clone(),
            kind: q.kind,
            options: q.options.clone(),
            descriptions: q.descriptions.clone(),
            labels: q.labels.clone(),
            label_ids,
            temperature: s.temperature[&q.kind],
        };

        if shared {
            let state_length = state_ids.len();
            let total = state_length + prompts.iter().map(Vec::len).sum::<usize>();
            let mut blocks = Vec::with_capacity(prompts.len());
            let mut end = state_length;
            for suffix in &prompts {
                blocks.push((end, end + suffix.len()));
                end += suffix.len();
            }
            let total_candidates: usize = candidates.iter().map(Vec::len).sum();
            if total > limit || total_candidates > s.max_candidates_per_read {
                if layout == Layout::StateSeesAllQuestions {
                    bail!(
                        "state_sees_all_questions request exceeds the read limit; splitting can change predictions"
                    );
                }
                bail!("state_sees_no_questions request exceeds the read limit");
            }
            let mask = MaskLayout {
                decision_attention_layout: layout,
                state_length,
                question_blocks: blocks,
                state_reads_questions: layout == Layout::StateSeesAllQuestions,
            };
            check(&[ReadShape { len: total, first_question: questions[0].name.clone(), mask: Some(mask.clone()) }])?;
            let mut ids = state_ids;
            ids.reserve_exact(total - state_length);
            let mut positions: Vec<u32> = Vec::with_capacity(total);
            positions.extend(0..state_length as u32);
            for suffix in &prompts {
                ids.extend_from_slice(suffix);
                positions.extend((state_length..state_length + suffix.len()).map(|p| p as u32));
            }
            let endpoints: Vec<Endpoint> = mask.question_blocks.iter().map(|&(_, e)| Endpoint(e)).collect();
            let read = PreparedRead {
                readout_rows: endpoints.iter().map(|e| e.readout_row()).collect(),
                endpoints,
                mask: Some(mask),
                questions: questions
                    .iter()
                    .zip(candidates)
                    .enumerate()
                    .map(|(i, (q, c))| make_question(i, q, c))
                    .collect(),
                ids,
                positions,
            };
            debug_assert!(read.readout_rows.iter().all(|r| read.ids[r.0] == readout));
            return Ok(vec![read]);
        }

        if candidates.iter().any(|c| c.len() > s.max_candidates_per_read) {
            bail!("A question exceeds max_candidates_per_read");
        }
        let shapes: Vec<ReadShape> = questions
            .iter()
            .zip(&prompts)
            .map(|(q, p)| ReadShape { len: state_ids.len() + p.len(), first_question: q.name.clone(), mask: None })
            .collect();
        check(&shapes)?;
        let n_reads = questions.len();
        let mut reads = Vec::with_capacity(n_reads);
        for (k, ((q, prompt), codes)) in questions.iter().zip(prompts).zip(candidates).enumerate() {
            let n = state_ids.len() + prompt.len();
            // The last read takes the state buffer itself; the others copy it into an exactly sized buffer.
            let mut ids = if k + 1 == n_reads {
                std::mem::take(&mut state_ids)
            } else {
                let mut v = Vec::with_capacity(n);
                v.extend_from_slice(&state_ids);
                v
            };
            ids.reserve_exact(prompt.len());
            ids.extend(prompt);
            reads.push(PreparedRead {
                positions: (0..n as u32).collect(),
                endpoints: vec![Endpoint(n)],
                readout_rows: vec![ReadoutRow(n - 1)],
                mask: None,
                questions: vec![make_question(0, q, codes)],
                ids,
            });
        }
        Ok(reads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowed_pairs_counts_the_mask() {
        for (state, qs) in [(5usize, vec![3usize, 1, 4]), (1, vec![1]), (7, vec![2, 2]), (0, vec![3, 5]), (4, vec![])] {
            let mut blocks = Vec::new();
            let mut end = state;
            for q in &qs {
                blocks.push((end, end + q));
                end += q;
            }
            for all in [false, true] {
                let m = MaskLayout {
                    decision_attention_layout: if all { Layout::StateSeesAllQuestions } else { Layout::StateSeesNoQuestions },
                    state_length: state,
                    question_blocks: blocks.clone(),
                    state_reads_questions: all,
                };
                let brute = (0..end).flat_map(|q| (0..end).map(move |k| (q, k))).filter(|&(q, k)| m.allowed(q, k)).count();
                assert_eq!(m.allowed_pairs(end), brute as u128, "S={state} Q={qs:?} all={all}");
                let shape = ReadShape { len: end, first_question: String::new(), mask: Some(m) };
                assert_eq!(shape.attention_pairs(), brute as u128);
            }
        }
        assert_eq!(ReadShape { len: 9, first_question: String::new(), mask: None }.attention_pairs(), 81);
    }
}
