//! Hugging Face Hub cache layout, without any networking: where
//! `grout-download` (and Python's `hf download`) put repositories, and
//! resolving `--model <org>/<name>` to a snapshot directory on disk.
//!
//! Layout (`huggingface_hub`'s): `<cache>/models--<org>--<name>/` holds
//! `blobs/<etag>` (the bytes, named by sha256 for LFS/Xet files and by git
//! blob id otherwise), `snapshots/<commit>/<path>` (relative symlinks into
//! `blobs/`) and `refs/<revision>` (the commit a branch pointed at when it
//! was last downloaded).

use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

/// The checkpoint grout runs; `grout-download` fetches it when no repo is given.
pub const DEFAULT_REPO: &str = "thinkingmachines/Inkling-2-Mini";

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
pub fn hub_cache_dir() -> Option<PathBuf> {
    if let Some(p) = env_path("HF_HUB_CACHE").or_else(|| env_path("HUGGINGFACE_HUB_CACHE")) {
        return Some(p);
    }
    hf_home().map(|h| h.join("hub"))
}

/// `$HF_HOME`, else `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`.
pub fn hf_home() -> Option<PathBuf> {
    if let Some(p) = env_path("HF_HOME") {
        return Some(p);
    }
    let cache = env_path("XDG_CACHE_HOME").or_else(|| env_path("HOME").map(|h| h.join(".cache")))?;
    Some(cache.join("huggingface"))
}

/// `<cache>/models--<org>--<name>`.
pub fn repo_cache_dir(cache: &Path, repo: &str) -> PathBuf {
    cache.join(format!("models--{}", repo.replace('/', "--")))
}

/// `org/name` with Hub-legal characters (and not an existing path).
pub fn looks_like_repo_id(s: &str) -> bool {
    let mut parts = s.split('/');
    let ok = |p: Option<&str>| {
        p.is_some_and(|p| {
            !p.is_empty()
                && !p.starts_with(['.', '-'])
                && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
    };
    ok(parts.next()) && ok(parts.next()) && parts.next().is_none() && !Path::new(s).exists()
}

/// Commit a revision resolves to in the local cache (a 40-hex commit is
/// taken as is; a branch or tag is looked up in `refs/`).
pub fn cached_commit(repo_dir: &Path, revision: &str) -> Option<String> {
    if revision.len() == 40 && revision.chars().all(|c| c.is_ascii_hexdigit()) {
        return Some(revision.to_string());
    }
    let commit = std::fs::read_to_string(repo_dir.join("refs").join(revision)).ok()?;
    Some(commit.trim().to_string())
}

/// The snapshot directory for `repo@revision` if it is in the local cache
/// (it must at least have `config.json`; no completeness check beyond that).
pub fn cached_snapshot(repo: &str, revision: &str) -> Option<PathBuf> {
    let repo_dir = repo_cache_dir(&hub_cache_dir()?, repo);
    let snap = repo_dir.join("snapshots").join(cached_commit(&repo_dir, revision)?);
    snap.join("config.json").is_file().then_some(snap)
}

/// Turns a `--model` argument into a checkpoint directory: an existing
/// directory is used as is; `org/name` is looked up in the Hugging Face
/// cache. Anything else is an error that says how to download the model.
pub fn resolve_model_arg(model: &Path) -> Result<PathBuf> {
    if model.is_dir() {
        return Ok(model.to_path_buf());
    }
    let s = model.to_string_lossy();
    if looks_like_repo_id(&s) {
        if let Some(snap) = cached_snapshot(&s, "main") {
            eprintln!("Using {s} from the Hugging Face cache: {}", snap.display());
            return Ok(snap);
        }
        bail!(
            "`{s}` is not a local directory and is not in the Hugging Face cache; download it with\n  \
             grout-download {s}\nor into a directory of your choice with\n  \
             grout-download {s} --local-dir <dir>   (then pass --model <dir>)"
        );
    }
    bail!(
        "model directory {} does not exist; download Inkling-2-Mini with\n  \
         grout-download {DEFAULT_REPO} --local-dir {}\n(or pass --model {DEFAULT_REPO} to use the Hugging Face cache)",
        model.display(),
        model.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_ids() {
        assert!(looks_like_repo_id("thinkingmachines/Inkling-2-Mini"));
        assert!(looks_like_repo_id("Qwen/Qwen3-0.6B"));
        assert!(!looks_like_repo_id("../hf_models/inkling_2_mini"));
        assert!(!looks_like_repo_id("/abs/path"));
        assert!(!looks_like_repo_id("a/b/c"));
        assert!(!looks_like_repo_id("noslash"));
        assert!(!looks_like_repo_id("a/"));
    }
}
