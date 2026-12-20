// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Whether this process may run the bump job at all.
//!
//! The project's supply chain rule is that a job that runs third party install scripts must not run as the user who
//! holds keys and push or signing credentials. The job therefore has two ways in:
//!
//! - `--manual`: an operator or helper runs it by hand, on a machine they choose.
//! - a runner marker: a file naming the dedicated user the job runs as. The job refuses unless the
//!   process is that user.
//!
//! In both modes the process must not be able to see push or signing credentials. That is checked,
//! not assumed: the environment, the home directory's credential files and the git configuration
//! are all inspected, and any check that cannot be completed counts as a refusal. Only the names of
//! what was found are reported, never a value.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process::Command;

/// Environment variables that carry a credential or point at a key store, by exact name.
pub const CREDENTIAL_ENV_NAMES: &[&str] = &[
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "GITLAB_TOKEN",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "SSH_PRIVATE_KEY",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GPG_AGENT_INFO",
    "GNUPGHOME",
    "CARGO_REGISTRY_TOKEN",
    "NPM_TOKEN",
    "PYPI_TOKEN",
    "TWINE_PASSWORD",
];

/// Any variable whose name ends in one of these is treated as a credential.
pub const CREDENTIAL_ENV_SUFFIXES: &[&str] =
    &["_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY", "_PRIVATE_KEY"];

/// The largest credential file the reader will open to look inside. Real ones are a few hundred
/// bytes; a file this size is not one this check can vouch for, so it is read no further.
const MAX_CREDENTIAL_FILE_BYTES: u64 = 1024 * 1024;

/// How the job was started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    /// Run by hand, under an explicit flag. No runner marker is needed.
    Manual,
    /// Run as the user the marker names. The process must be that user.
    Dedicated { marker_user: String },
}

/// The variable names in `names` that look like credentials. Values are never inspected or kept.
pub fn env_refusals(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut found: Vec<String> = names
        .into_iter()
        .filter(|n| {
            CREDENTIAL_ENV_NAMES.contains(&n.as_str())
                || CREDENTIAL_ENV_SUFFIXES.iter().any(|s| n.ends_with(s))
        })
        .map(|n| format!("environment variable {n} is set"))
        .collect();
    found.sort();
    found.dedup();
    found
}

/// Credential files and key stores under a home directory. A file that exists but cannot be
/// examined is an error, not a clean bill: the check fails closed.
pub fn home_refusals(home: &Path) -> Result<Vec<String>, String> {
    let mut found = Vec::new();

    for name in list_dir(&home.join(".ssh"))? {
        if name.starts_with("id_") && !name.ends_with(".pub") {
            found.push(format!("an SSH private key ~/.ssh/{name} is present"));
        }
    }
    if exists(&home.join(".git-credentials"))? {
        found.push("a git credential store ~/.git-credentials is present".to_string());
    }
    if !list_dir(&home.join(".gnupg").join("private-keys-v1.d"))?.is_empty() {
        found.push("GnuPG private keys are present under ~/.gnupg".to_string());
    }
    for rel in [".pypirc", ".cargo/credentials", ".cargo/credentials.toml"] {
        if exists(&home.join(rel))? {
            found.push(format!("a registry credential file ~/{rel} is present"));
        }
    }
    let npmrc = home.join(".npmrc");
    if exists(&npmrc)? {
        let text = read_small(&npmrc)?;
        if text.contains("_authToken") {
            found.push("an npm auth token is set in ~/.npmrc".to_string());
        }
    }
    found.sort();
    Ok(found)
}

fn list_dir(path: &Path) -> Result<Vec<String>, String> {
    match fs::read_dir(path) {
        Ok(entries) => {
            let mut names = Vec::new();
            for entry in entries {
                let entry = entry.map_err(|e| format!("could not list {}: {e}", path.display()))?;
                names.push(entry.file_name().to_string_lossy().into_owned());
            }
            names.sort();
            Ok(names)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("could not look inside {}: {e}", path.display())),
    }
}

fn exists(path: &Path) -> Result<bool, String> {
    match fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("could not look at {}: {e}", path.display())),
    }
}

fn read_small(path: &Path) -> Result<String, String> {
    let meta =
        fs::metadata(path).map_err(|e| format!("could not look at {}: {e}", path.display()))?;
    if meta.len() > MAX_CREDENTIAL_FILE_BYTES {
        return Err(format!(
            "{} is larger than the {MAX_CREDENTIAL_FILE_BYTES} byte limit this check reads",
            path.display()
        ));
    }
    fs::read_to_string(path).map_err(|e| format!("could not read {}: {e}", path.display()))
}

/// The value git reports for `key` in `repo`, or None when it is unset.
///
/// `git config --get` exits 1 for an unset key and 0 for a set one. Anything else (no repository,
/// git missing, a broken configuration) is an error, because a check that cannot read the answer
/// must not report that there is nothing to find.
pub fn git_config_value(repo: &Path, key: &str) -> Result<Option<String>, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["config", "--get", key])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("could not run git to read {key}: {e}"))?;
    interpret_config_output(
        output.status.code(),
        &String::from_utf8_lossy(&output.stdout),
        key,
    )
}

/// The meaning of one `git config --get` result. Split out so every exit code is testable.
pub fn interpret_config_output(
    code: Option<i32>,
    stdout: &str,
    key: &str,
) -> Result<Option<String>, String> {
    match code {
        Some(0) => Ok(Some(stdout.trim().to_string())),
        Some(1) => Ok(None),
        other => Err(format!(
            "git could not report {key} (exit {other:?}); refusing rather than guessing"
        )),
    }
}

/// Git remotes with a password or token written into their URL.
pub fn remote_refusals(repo: &Path) -> Result<Vec<String>, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["config", "--get-regexp", r"^remote\..*\.url$"])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("could not run git to read the remotes: {e}"))?;
    let text = match output.status.code() {
        Some(0) => String::from_utf8_lossy(&output.stdout).into_owned(),
        Some(1) => String::new(),
        other => {
            return Err(format!(
                "git could not list the remotes (exit {other:?}); refusing rather than guessing"
            ))
        }
    };
    remote_text_refusals(&text)
}

/// Reads `git config --get-regexp` output, one `key value` pair per line. A line with no value is
/// refused rather than skipped, because a skipped remote is a credential nobody checked. The
/// message never repeats the line, since the line may carry the credential itself.
fn remote_text_refusals(text: &str) -> Result<Vec<String>, String> {
    let mut found = Vec::new();
    for line in text.lines() {
        let Some((key, url)) = line.split_once(' ') else {
            return Err(
                "git printed a remote line with no value; refusing rather than guessing"
                    .to_string(),
            );
        };
        if url_has_userinfo(url) {
            found.push(format!("{key} carries a password or token in its URL"));
        }
    }
    Ok(found)
}

/// True for a URL that writes a user name and password (or a bare token) into its authority, as in
/// `https://user:secret@host/...`. The scp form `git@host:path` has a user but no password and is
/// the normal way to name an SSH remote, so it is not refused.
pub fn url_has_userinfo(url: &str) -> bool {
    let Some(scheme_end) = url.find("://") else {
        return false;
    };
    let rest = &url[scheme_end + 3..];
    let authority = rest.split('/').next().unwrap_or("");
    authority.contains('@')
}

/// Reads the user a runner marker names. The marker is a file with a single line
/// `user = "name"`. Anything else is refused, so a half-written marker cannot be mistaken for one.
pub fn marker_user(text: &str) -> Result<String, String> {
    let mut found: Vec<&str> = Vec::new();
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let Some(value) = line
            .strip_prefix("user = \"")
            .and_then(|r| r.strip_suffix('"'))
        else {
            return Err(format!(
                "the runner marker has a line that is not user = \"name\": {line:?}"
            ));
        };
        found.push(value);
    }
    match found.as_slice() {
        [one]
            if !one.is_empty()
                && one
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) =>
        {
            Ok((*one).to_string())
        }
        [_] => Err(
            "the runner marker names a user with characters a login name does not use".to_string(),
        ),
        [] => Err("the runner marker names no user".to_string()),
        _ => Err("the runner marker names more than one user".to_string()),
    }
}

/// The decision. Returns every reason the run is refused, or Ok when it may proceed.
pub fn authorise(
    mode: &Mode,
    current_user: Option<&str>,
    visible: &[String],
) -> Result<(), Vec<String>> {
    let mut reasons: Vec<String> = visible.to_vec();
    if let Mode::Dedicated { marker_user } = mode {
        match current_user {
            None => {
                reasons.push("the current user cannot be read from USER or USERNAME".to_string())
            }
            Some(user) if user != marker_user => reasons.push(format!(
                "this process runs as {user:?} but the runner marker names {marker_user:?}"
            )),
            Some(_) => {}
        }
    }
    if reasons.is_empty() {
        Ok(())
    } else {
        Err(reasons)
    }
}

#[cfg(test)]
pub mod testutil {
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// A fresh directory under the system temp dir, unique per process and call.
    pub fn scratch_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("sbz-xtask-{}-{tag}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create a scratch directory for a test");
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::scratch_dir;
    use super::*;

    #[test]
    fn env_names_are_refused_by_name_and_never_by_value() {
        let names = vec![
            "GITHUB_TOKEN".to_string(),
            "MY_SERVICE_SECRET".to_string(),
            "DB_PASSWORD".to_string(),
            "SOMETHING_API_KEY".to_string(),
            "SIGN_PRIVATE_KEY".to_string(),
            "PATH".to_string(),
            "HOME".to_string(),
            "GITHUB_TOKEN".to_string(),
        ];
        let found = env_refusals(names);
        assert_eq!(found.len(), 5, "{found:?}");
        assert!(found.iter().all(|f| f.starts_with("environment variable ")));
        assert!(found.iter().all(|f| f.ends_with(" is set")));
        assert!(!found.iter().any(|f| f.contains("PATH")));
        assert!(!found.iter().any(|f| f.contains("HOME")));
    }

    #[test]
    fn a_clean_environment_passes() {
        assert!(env_refusals(vec!["PATH".to_string(), "LANG".to_string()]).is_empty());
    }

    #[test]
    fn userinfo_in_a_url_is_refused_and_scp_style_is_not() {
        assert!(url_has_userinfo(
            "https://user:secret@host.example/repo.git"
        ));
        assert!(url_has_userinfo("https://ghp_token@host.example/repo.git"));
        assert!(!url_has_userinfo("https://host.example/repo.git"));
        assert!(!url_has_userinfo("git@host.example:repo.git"));
        assert!(!url_has_userinfo("https://host.example/path@with-at.git"));
    }

    #[test]
    fn remote_lines_are_checked_and_a_line_without_a_value_is_refused() {
        let found = remote_text_refusals(
            "remote.origin.url https://user:secret@example.invalid/r.git\nremote.mirror.url git@example.invalid:r.git\n",
        )
        .unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("remote.origin.url"), "{found:?}");
        assert!(!found[0].contains("secret"), "{found:?}");
        assert!(remote_text_refusals("").unwrap().is_empty());
        let err = remote_text_refusals("remote.origin.url\n").unwrap_err();
        assert!(err.contains("refusing"), "{err}");
    }

    #[test]
    fn a_repository_with_a_credential_in_its_remote_is_refused_by_the_real_probe() {
        let repo = scratch_dir("remote-probe");
        let init = std::process::Command::new("git")
            .arg("init")
            .arg("-q")
            .arg(&repo)
            .status()
            .expect("git must be installed for the remote tests");
        assert!(init.success());
        assert!(remote_refusals(&repo).unwrap().is_empty());
        let added = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args([
                "remote",
                "add",
                "origin",
                "https://user:secret@example.invalid/r.git",
            ])
            .status()
            .expect("git must be installed for the remote tests");
        assert!(added.success());
        let found = remote_refusals(&repo).unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(!found[0].contains("secret"), "{found:?}");
        std::fs::remove_dir_all(&repo).unwrap();
    }

    #[test]
    fn git_exit_codes_are_read_as_set_unset_or_unknown() {
        assert_eq!(
            interpret_config_output(Some(0), "value\n", "k"),
            Ok(Some("value".to_string()))
        );
        assert_eq!(interpret_config_output(Some(1), "", "k"), Ok(None));
        assert!(interpret_config_output(Some(128), "", "k")
            .unwrap_err()
            .contains("refusing"));
        assert!(interpret_config_output(None, "", "k")
            .unwrap_err()
            .contains("refusing"));
    }

    #[test]
    fn the_runner_marker_must_name_exactly_one_plausible_user() {
        assert_eq!(
            marker_user("user = \"fastmover\"\n"),
            Ok("fastmover".to_string())
        );
        assert_eq!(
            marker_user("# runner\n\nuser = \"ci.runner-1\"\n"),
            Ok("ci.runner-1".to_string())
        );
        assert!(marker_user("").unwrap_err().contains("no user"));
        assert!(marker_user("user = \"a\"\nuser = \"b\"\n")
            .unwrap_err()
            .contains("more than one"));
        assert!(marker_user("user = \"\"\n")
            .unwrap_err()
            .contains("login name"));
        assert!(marker_user("user = \"has space\"\n")
            .unwrap_err()
            .contains("login name"));
        assert!(marker_user("owner = \"x\"\n")
            .unwrap_err()
            .contains("not user"));
    }

    #[test]
    fn authorise_refuses_visible_credentials_in_every_mode() {
        let visible = vec!["environment variable GITHUB_TOKEN is set".to_string()];
        let err = authorise(&Mode::Manual, Some("helper"), &visible).unwrap_err();
        assert_eq!(err, visible);
        let dedicated = Mode::Dedicated {
            marker_user: "fastmover".into(),
        };
        assert!(authorise(&dedicated, Some("fastmover"), &visible).is_err());
    }

    #[test]
    fn authorise_in_dedicated_mode_needs_the_marked_user() {
        let dedicated = Mode::Dedicated {
            marker_user: "fastmover".into(),
        };
        assert!(authorise(&dedicated, Some("fastmover"), &[]).is_ok());
        let wrong = authorise(&dedicated, Some("diwug"), &[]).unwrap_err();
        assert!(wrong[0].contains("runs as \"diwug\""), "{wrong:?}");
        let unknown = authorise(&dedicated, None, &[]).unwrap_err();
        assert!(unknown[0].contains("cannot be read"), "{unknown:?}");
    }

    #[test]
    fn manual_mode_needs_no_marker_when_nothing_is_visible() {
        assert!(authorise(&Mode::Manual, Some("anyone"), &[]).is_ok());
        assert!(authorise(&Mode::Manual, None, &[]).is_ok());
    }

    #[test]
    fn a_home_with_no_credentials_is_clean() {
        let home = scratch_dir("clean-home");
        std::fs::write(home.join(".ssh-note"), "not a key dir").unwrap();
        assert_eq!(home_refusals(&home), Ok(Vec::new()));
        std::fs::remove_dir_all(&home).expect("clean up the scratch directory");
    }

    #[test]
    fn a_home_with_credentials_names_each_one() {
        let home = scratch_dir("dirty-home");
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::write(home.join(".ssh").join("id_ed25519"), "key").unwrap();
        std::fs::write(home.join(".ssh").join("id_ed25519.pub"), "pub").unwrap();
        std::fs::write(home.join(".ssh").join("known_hosts"), "hosts").unwrap();
        std::fs::write(home.join(".git-credentials"), "x").unwrap();
        std::fs::write(home.join(".pypirc"), "x").unwrap();
        std::fs::create_dir_all(home.join(".cargo")).unwrap();
        std::fs::write(home.join(".cargo").join("credentials.toml"), "x").unwrap();
        std::fs::write(
            home.join(".npmrc"),
            "//registry.npmjs.org/:_authToken=abc\n",
        )
        .unwrap();
        std::fs::create_dir_all(home.join(".gnupg").join("private-keys-v1.d")).unwrap();
        std::fs::write(
            home.join(".gnupg").join("private-keys-v1.d").join("k.key"),
            "k",
        )
        .unwrap();
        let found = home_refusals(&home).unwrap();
        std::fs::remove_dir_all(&home).expect("clean up the scratch directory");
        assert_eq!(found.len(), 6, "{found:#?}");
        assert!(found.iter().any(|f| f.contains("id_ed25519")));
        assert!(!found.iter().any(|f| f.contains("known_hosts")));
        assert!(!found.iter().any(|f| f.contains(".pub")));
        assert!(found.iter().any(|f| f.contains("npm auth token")));
    }

    #[test]
    fn an_empty_gnupg_key_directory_is_not_a_key() {
        let home = scratch_dir("empty-gnupg");
        std::fs::create_dir_all(home.join(".gnupg").join("private-keys-v1.d")).unwrap();
        std::fs::create_dir_all(home.join(".npmrc-dir-not-a-file")).unwrap();
        std::fs::write(home.join(".npmrc"), "registry=https://example.test/\n").unwrap();
        let found = home_refusals(&home).unwrap();
        std::fs::remove_dir_all(&home).expect("clean up the scratch directory");
        assert!(found.is_empty(), "{found:?}");
    }

    #[test]
    fn a_home_path_that_cannot_be_examined_fails_closed() {
        let home = scratch_dir("blocked-home");
        std::fs::write(home.join(".ssh"), "a file where a directory should be").unwrap();
        let err = home_refusals(&home).unwrap_err();
        std::fs::remove_dir_all(&home).expect("clean up the scratch directory");
        assert!(err.contains("could not look inside"), "{err}");
    }

    #[test]
    fn an_oversized_npmrc_fails_closed() {
        let home = scratch_dir("big-npmrc");
        let big = vec![b'a'; (MAX_CREDENTIAL_FILE_BYTES + 1) as usize];
        std::fs::write(home.join(".npmrc"), big).unwrap();
        let err = home_refusals(&home).unwrap_err();
        std::fs::remove_dir_all(&home).expect("clean up the scratch directory");
        assert!(err.contains("byte limit"), "{err}");
    }

    #[test]
    fn a_missing_git_repository_is_an_error_not_a_clean_result() {
        let missing = std::env::temp_dir().join("sbz-xtask-no-such-repo-for-a-test");
        assert!(git_config_value(&missing, "user.signingkey").is_err());
        assert!(remote_refusals(&missing).is_err());
    }
}
