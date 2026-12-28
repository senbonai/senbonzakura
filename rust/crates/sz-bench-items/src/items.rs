// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The non-blank lines of an items file, numbered as `read_items` numbers them.
//!
//! The JSON on each line is parsed by the caller, so a line that is not valid JSON, or is not an object
//! with an `id` and a `prompt`, is refused where it is parsed, with the same message as before. This
//! module only decides which lines are rows and what number each has.

use crate::text::{py_strip, universal_lines};

/// Each non-blank line with its 1-based number, in file order. A line is blank when it is empty after
/// `str.strip()`, the test `read_items` applies.
pub fn item_lines(text: &str) -> Vec<(usize, String)> {
    universal_lines(text)
        .into_iter()
        .enumerate()
        .filter(|(_, line)| !py_strip(line).is_empty())
        .map(|(i, line)| (i + 1, line))
        .collect()
}
