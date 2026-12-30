// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Whether a reply's tokens end in a repeating loop.

/// The shortest period `p` for which the last `max(min_span, min_repeats * p)` tokens repeat every `p` tokens,
/// or `None` when there is none with `p` at most `max_period`. Only exact repetition counts.
///
/// The cost is bounded by `max_period * max(min_span, min_repeats * max_period)` comparisons.
pub fn repeating_period(
    tokens: &[i64],
    max_period: usize,
    min_repeats: usize,
    min_span: usize,
) -> Option<usize> {
    for period in 1..=max_period {
        let span = min_repeats.saturating_mul(period).max(min_span);
        if span > tokens.len() {
            return None;
        }
        // SAFETY: `span <= tokens.len()` was checked above.
        let tail = &tokens[tokens.len() - span..];
        if span > period && tail[period..] == tail[..span - period] {
            return Some(period);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::repeating_period;

    fn cycle(unit: &[i64], times: usize) -> Vec<i64> {
        unit.iter()
            .copied()
            .cycle()
            .take(unit.len() * times)
            .collect()
    }

    #[test]
    fn finds_the_shortest_period() {
        assert_eq!(repeating_period(&cycle(&[7], 16), 8, 4, 16), Some(1));
        assert_eq!(repeating_period(&cycle(&[1, 2, 3], 8), 8, 4, 16), Some(3));
    }

    #[test]
    fn reads_only_the_tail() {
        let mut tokens: Vec<i64> = (100..140).collect();
        tokens.extend(cycle(&[1, 2], 10));
        assert_eq!(repeating_period(&tokens, 8, 4, 16), Some(2));
    }

    #[test]
    fn needs_the_whole_span() {
        assert_eq!(repeating_period(&cycle(&[1, 2], 7), 8, 4, 16), None);
        assert_eq!(repeating_period(&cycle(&[1, 2], 8), 8, 4, 16), Some(2));
    }

    #[test]
    fn needs_the_minimum_repeats_for_a_long_period() {
        let unit: Vec<i64> = (0..6).collect();
        assert_eq!(repeating_period(&cycle(&unit, 3), 8, 4, 16), None);
        assert_eq!(repeating_period(&cycle(&unit, 4), 8, 4, 16), Some(6));
    }

    #[test]
    fn one_changed_token_breaks_the_loop() {
        let mut tokens = cycle(&[1, 2, 3, 4], 8);
        tokens[24] = 9;
        assert_eq!(repeating_period(&tokens, 8, 4, 16), None);
    }

    #[test]
    fn a_period_above_the_limit_is_not_reported() {
        let unit: Vec<i64> = (0..9).collect();
        assert_eq!(repeating_period(&cycle(&unit, 4), 8, 4, 16), None);
    }

    #[test]
    fn empty_and_degenerate_limits_find_nothing() {
        assert_eq!(repeating_period(&[], 8, 4, 16), None);
        assert_eq!(repeating_period(&cycle(&[1], 20), 0, 4, 16), None);
        assert_eq!(repeating_period(&[1], 8, 0, 0), None);
    }
}
