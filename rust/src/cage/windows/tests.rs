// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The decisions of the Windows wall, checked on every platform. The calls into Windows are tested
//! against a real Windows in `live_tests`.

use super::*;
use crate::cage::{Device, Mount};

fn spec() -> CageSpec {
    let mut spec = CageSpec::new(
        r"C:\data\model",
        r"C:\data\scratch",
        vec![r"C:\app\venv\Scripts\python.exe".into(), "-u".into()],
    );
    spec.mounts = vec![Mount {
        kind: MountKind::RoBind,
        src: r"C:\app\venv".into(),
        dst: r"C:\app\venv".into(),
    }];
    spec.pythonpath = vec![PathBuf::from(r"C:\app\src")];
    spec
}

fn launch() -> Launch {
    Launch {
        device: Device::Cpu,
        gpu_nodes: Vec::new(),
        memory_bytes: 1 << 30,
        available_bytes: Some(2 << 30),
        tasks: 300,
        notice: None,
    }
}

fn shape(spec: &CageSpec) -> Result<(), String> {
    check_spec(spec, Some(r"C:\Users\someone"))
}

#[test]
fn components_ignore_case_separators_and_the_verbatim_prefix() {
    assert_eq!(components(r"C:\Data/Model\"), vec!["c:", "data", "model"]);
    assert_eq!(components(r"\\?\C:\Data"), vec!["c:", "data"]);
    assert_eq!(components(r"\\.\C:\Data"), vec!["c:", "data"]);
    assert!(components("").is_empty());
}

#[test]
fn within_means_the_same_folder_or_below_it() {
    let outer = components(r"C:\a\b");
    assert!(is_within(&components(r"c:\A\b"), &outer));
    assert!(is_within(&components(r"C:\a\b\c\d"), &outer));
    assert!(!is_within(&components(r"C:\a"), &outer));
    assert!(!is_within(&components(r"C:\a\bc"), &outer));
}

#[test]
fn a_drive_path_is_recognised_in_its_plain_and_verbatim_forms_only() {
    for yes in [r"C:\x", "C:/x", r"\\?\C:\x", r"d:\"] {
        assert!(is_drive_absolute(yes), "{yes}");
    }
    for no in [
        "",
        "C:",
        "C:x",
        r"\\server\share\x",
        r"\x",
        "/x",
        "1:\\x",
        r"\\?\UNC\server\share",
    ] {
        assert!(!is_drive_absolute(no), "{no}");
    }
}

#[test]
fn a_verbatim_drive_path_is_shown_plain_and_a_share_is_left_alone() {
    assert_eq!(plain_path(r"\\?\C:\a\b"), r"C:\a\b");
    assert_eq!(plain_path(r"C:\a"), r"C:\a");
    assert_eq!(plain_path(r"\\?\UNC\server\share"), r"\\?\UNC\server\share");
}

#[test]
fn arguments_are_quoted_so_the_child_reads_them_back_as_written() {
    assert_eq!(quote_arg("plain"), "plain");
    assert_eq!(quote_arg(""), "\"\"");
    assert_eq!(quote_arg("two words"), "\"two words\"");
    assert_eq!(quote_arg("say \"hi\""), "\"say \\\"hi\\\"\"");
    assert_eq!(
        quote_arg(r"C:\dir with space\"),
        "\"C:\\dir with space\\\\\""
    );
    assert_eq!(quote_arg(r"a\\b c"), "\"a\\\\b c\"");
    assert_eq!(quote_arg("tab\there"), "\"tab\there\"");
}

#[test]
fn the_command_line_joins_the_quoted_parts() {
    let entry = vec![
        r"C:\Program Files\py\python.exe".to_string(),
        "-u".into(),
        "a b".into(),
    ];
    assert_eq!(
        command_line(&entry),
        "\"C:\\Program Files\\py\\python.exe\" -u \"a b\""
    );
}

#[test]
fn an_environment_block_is_sorted_ended_by_two_nuls_and_leaves_out_what_would_end_it_early() {
    let vars = vec![
        ("b".to_string(), "2".to_string()),
        ("A".to_string(), "1".to_string()),
        ("bad\0name".to_string(), "x".to_string()),
        ("bad=name".to_string(), "x".to_string()),
        ("".to_string(), "x".to_string()),
        ("ok".to_string(), "va\0lue".to_string()),
    ];
    let block = environment_block(&vars);
    let text = String::from_utf16(&block).expect("the block is UTF-16");
    assert_eq!(text, "A=1\0b=2\0\0");
}

#[test]
fn an_empty_environment_is_still_a_valid_block() {
    assert_eq!(environment_block(&[]), vec![0, 0]);
}

#[test]
fn the_child_environment_names_the_folders_and_carries_nothing_of_the_apps() {
    let vars = child_environment(&spec(), r"C:\Windows");
    let get = |name: &str| {
        vars.iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    };
    assert_eq!(get("SBZ_WALL_MODEL").as_deref(), Some(r"C:\data\model"));
    assert_eq!(get("SBZ_WALL_SCRATCH").as_deref(), Some(r"C:\data\scratch"));
    assert_eq!(get("TEMP").as_deref(), Some(r"C:\data\scratch\tmp"));
    assert_eq!(get("HOME").as_deref(), Some(r"C:\data\scratch\home"));
    assert_eq!(get("PYTHONPATH").as_deref(), Some(r"C:\app\src"));
    assert_eq!(
        get("PATH").as_deref(),
        Some(r"C:\Windows\System32;C:\Windows;C:\app\venv")
    );
    assert_eq!(get("NO_PROXY").as_deref(), Some("*"));
    let names: Vec<String> = vars.iter().map(|(name, _)| name.to_uppercase()).collect();
    for banned in ["HF_TOKEN", "USERNAME", "COMPUTERNAME", "APPDATA_REAL"] {
        assert!(!names.iter().any(|name| name == banned));
    }
}

#[test]
fn without_a_pythonpath_the_variable_is_left_out() {
    let mut bare = spec();
    bare.pythonpath.clear();
    let vars = child_environment(&bare, r"C:\Windows");
    assert!(!vars.iter().any(|(name, _)| name == "PYTHONPATH"));
}

#[test]
fn the_profile_name_is_unique_per_run_and_fits_what_windows_allows() {
    let one = profile_name(4242, 1, 123_456_789);
    let two = profile_name(4242, 2, 123_456_789);
    assert_ne!(one, two);
    assert!(one.starts_with(PROFILE_PREFIX));
    for name in [&one, &profile_name(u32::MAX, u64::MAX, u128::MAX)] {
        assert!(name.len() <= 64, "{name}");
        assert!(
            name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'),
            "{name}"
        );
    }
}

#[test]
fn the_process_limit_follows_the_plan_within_its_bounds() {
    assert_eq!(process_limit(1), MIN_PROCESS_LIMIT as u32);
    assert_eq!(process_limit(10), 10);
    assert_eq!(process_limit(4096), WINDOWS_PROCESS_LIMIT as u32);
}

#[test]
fn the_job_plan_carries_the_memory_the_processes_and_the_time() {
    let plan = job_plan(&spec(), &launch());
    assert_eq!(plan.memory_bytes, 1 << 30);
    assert_eq!(plan.processes, WINDOWS_PROCESS_LIMIT as u32);
    assert_eq!(plan.user_time_100ns, spec().cpu_seconds as i64 * 10_000_000);
    let mut huge = spec();
    huge.cpu_seconds = u64::MAX;
    assert_eq!(job_plan(&huge, &launch()).user_time_100ns, i64::MAX);
}

#[test]
fn the_runtime_folders_are_each_named_once_and_none_sits_inside_another() {
    let mut s = spec();
    s.mounts.push(Mount {
        kind: MountKind::RoBind,
        src: r"c:\APP\venv".into(),
        dst: r"c:\APP\venv".into(),
    });
    s.mounts.push(Mount {
        kind: MountKind::RoBind,
        src: r"C:\app\venv\Lib".into(),
        dst: r"C:\app\venv\Lib".into(),
    });
    s.mounts.push(Mount {
        kind: MountKind::Symlink,
        src: "usr/bin".into(),
        dst: r"C:\bin".into(),
    });
    s.pythonpath.push(PathBuf::from(r"C:\other\src"));
    let folders: Vec<String> = runtime_folders(&s)
        .iter()
        .map(|p| p.to_string_lossy().to_lowercase())
        .collect();
    assert_eq!(
        folders,
        vec![r"c:\app\venv", r"c:\app\src", r"c:\other\src"]
    );
}

#[test]
fn a_well_formed_spec_passes() {
    assert_eq!(shape(&spec()), Ok(()));
}

#[test]
fn a_folder_that_is_not_on_a_drive_is_refused() {
    let mut s = spec();
    s.model_dir = PathBuf::from(r"\\server\share\model");
    assert!(shape(&s).unwrap_err().contains("not a path on a drive"));
    let mut s = spec();
    s.scratch_dir = PathBuf::from("scratch");
    assert!(shape(&s).unwrap_err().contains("scratch folder"));
}

#[test]
fn a_whole_drive_is_refused_as_model_or_scratch() {
    let mut s = spec();
    s.model_dir = PathBuf::from(r"C:\");
    assert!(shape(&s).unwrap_err().contains("whole drive"));
}

#[test]
fn scratch_inside_the_model_or_the_model_inside_scratch_is_refused() {
    let mut s = spec();
    s.scratch_dir = PathBuf::from(r"C:\data\model\scratch");
    assert!(shape(&s).unwrap_err().contains("overlap"));
    let mut s = spec();
    s.model_dir = PathBuf::from(r"c:\DATA\scratch\model");
    assert!(shape(&s).unwrap_err().contains("overlap"));
    let mut s = spec();
    s.scratch_dir = s.model_dir.clone();
    assert!(shape(&s).unwrap_err().contains("overlap"));
}

#[test]
fn an_entry_that_is_not_a_drive_path_is_refused() {
    let mut s = spec();
    s.entry = vec!["python.exe".into()];
    assert!(shape(&s).unwrap_err().contains("entry program"));
    s.entry = Vec::new();
    assert!(shape(&s).unwrap_err().contains("entry program"));
}

#[test]
fn a_folder_that_holds_the_whole_profile_is_refused_wherever_it_appears() {
    let mut s = spec();
    s.model_dir = PathBuf::from(r"C:\Users");
    assert!(shape(&s).unwrap_err().contains("whole profile"));
    let mut s = spec();
    s.scratch_dir = PathBuf::from(r"c:\users\SOMEONE");
    assert!(shape(&s).unwrap_err().contains("whole profile"));
    let mut s = spec();
    s.pythonpath = vec![PathBuf::from(r"C:\Users")];
    assert!(shape(&s).unwrap_err().contains("whole profile"));
    let mut s = spec();
    s.mounts[0].src = r"C:\Users\someone".into();
    s.mounts[0].dst = r"C:\Users\someone".into();
    assert!(shape(&s).unwrap_err().contains("whole profile"));
}

#[test]
fn a_folder_inside_the_profile_is_fine_because_only_what_holds_the_profile_is_refused() {
    let mut s = spec();
    s.model_dir = PathBuf::from(r"C:\Users\someone\models\small");
    s.scratch_dir = PathBuf::from(r"C:\Users\someone\AppData\Local\Temp\run");
    assert_eq!(shape(&s), Ok(()));
}

#[test]
fn a_mount_that_is_not_a_plain_read_mount_is_refused() {
    let mut s = spec();
    s.mounts[0].kind = MountKind::RoBindFile;
    assert!(shape(&s).unwrap_err().contains("not a plain read mount"));
    s.mounts[0].kind = MountKind::Symlink;
    assert!(shape(&s).unwrap_err().contains("not a plain read mount"));
}

#[test]
fn a_mount_that_names_a_different_folder_at_each_end_is_refused() {
    let mut s = spec();
    s.mounts[0].dst = r"C:\elsewhere".into();
    assert!(shape(&s).unwrap_err().contains("different folder"));
}

#[test]
fn a_program_folder_that_is_a_whole_drive_or_not_a_drive_path_is_refused() {
    let mut s = spec();
    s.pythonpath = vec![PathBuf::from(r"C:\")];
    assert!(shape(&s).unwrap_err().contains("whole drive"));
    let mut s = spec();
    s.pythonpath = vec![PathBuf::from("src")];
    assert!(shape(&s).unwrap_err().contains("not a folder on a drive"));
}

#[test]
fn a_program_folder_that_holds_the_model_is_refused_so_the_model_is_not_readable_twice_over() {
    let mut s = spec();
    s.pythonpath = vec![PathBuf::from(r"C:\data")];
    assert!(shape(&s)
        .unwrap_err()
        .contains("holds the model or scratch folder"));
}

#[test]
fn a_missing_profile_folder_skips_only_the_profile_check() {
    let mut s = spec();
    s.model_dir = PathBuf::from(r"C:\Users");
    assert_eq!(check_spec(&s, None), Ok(()));
}

#[test]
fn the_refusals_carry_the_launchers_plain_sentences_and_the_detail() {
    let spec = spec_refusal("because".into());
    assert_eq!(spec.reason, REASON_SPEC_INVALID);
    assert_eq!(spec.detail, "because");
    let folder = folder_refusal("link".into());
    assert_eq!(folder.reason, REASON_FOLDER_UNSAFE);
    let err = io::Error::other("nope");
    assert_eq!(io_detail("the step", &err), "the step: nope");
}

#[test]
fn a_folder_is_made_canonical_and_shown_plain() {
    let here = std::env::temp_dir();
    let plain = canonical_plain(&here).expect("the temp folder resolves");
    assert!(!plain.to_string_lossy().starts_with(r"\\?\"));
    assert!(canonical_plain(&here.join("winwall-no-such-folder-here")).is_err());
}

#[cfg(windows)]
mod live_tests;

#[test]
fn a_further_folder_is_on_a_drive_and_never_holds_the_whole_profile() {
    let profile = Some(r"C:\Users\ann");
    assert_eq!(grantable(r"C:\Users\ann\work", profile), Ok(()));
    assert_eq!(grantable(r"D:\projects\one", None), Ok(()));
    for bad in [
        r"C:\",
        r"C:",
        r"work",
        r"\\server\share\x",
        r"C:\Users",
        r"c:\users\ANN",
    ] {
        assert!(grantable(bad, profile).is_err(), "{bad}");
    }
}
