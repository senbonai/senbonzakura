// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::items::item_lines;

#[test]
fn blank_lines_are_skipped_and_numbers_keep_their_place() {
    let got = item_lines("{\"a\":1}\n\n   \n{\"b\":2}\n");
    assert_eq!(
        got,
        vec![
            (1, "{\"a\":1}\n".to_string()),
            (4, "{\"b\":2}\n".to_string())
        ]
    );
}

#[test]
fn carriage_returns_count_as_line_ends() {
    let got = item_lines("x\r\n\r\ny");
    assert_eq!(got, vec![(1, "x\n".to_string()), (3, "y".to_string())]);
}

#[test]
fn a_file_of_only_blank_lines_has_no_rows() {
    assert!(item_lines("\n \t\n").is_empty());
}
