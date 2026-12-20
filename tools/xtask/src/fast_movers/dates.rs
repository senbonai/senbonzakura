// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Calendar days for the cooldown and the hold expiry.
//!
//! A day is counted from 1970-01-01 as a plain integer, so the difference between two days is a
//! whole number of days with no time zone involved. That is the same answer Python gives when it
//! subtracts two `date` values, which is what `src/senbonzakura/vendoring.py` does.

use std::fmt;

/// A calendar day, counted from 1970-01-01.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Day(i64);

impl Day {
    /// A day from its parts. Refuses months and days that do not exist, including 29 February in
    /// a common year, rather than rolling them forward into a different day.
    pub fn from_ymd(year: i64, month: u32, day: u32) -> Result<Day, String> {
        if !(1..=12).contains(&month) {
            return Err(format!("month {month} does not exist"));
        }
        if day == 0 || day > days_in_month(year, month) {
            return Err(format!("{year:04}-{month:02}-{day:02} does not exist"));
        }
        Ok(Day(days_from_civil(year, month, day)))
    }

    /// The calendar day an ISO date or timestamp falls on. The time part, if there is one, is
    /// checked for shape and then ignored: the cooldown counts whole days, and a release published
    /// at 23:56 UTC on the 18th is a release from the 18th.
    pub fn parse(text: &str) -> Result<Day, String> {
        let bytes = text.as_bytes();
        let shape_ok = bytes.len() >= 10
            && bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[..4].iter().all(u8::is_ascii_digit)
            && bytes[5..7].iter().all(u8::is_ascii_digit)
            && bytes[8..10].iter().all(u8::is_ascii_digit);
        if !shape_ok {
            return Err(format!("{text:?} is not an ISO date (YYYY-MM-DD)"));
        }
        if bytes.len() > 10 && !is_time_suffix(&bytes[10..]) {
            return Err(format!(
                "{text:?} has a time part this reader does not understand"
            ));
        }
        let year: i64 = text[0..4]
            .parse()
            .map_err(|_| format!("bad year in {text:?}"))?;
        let month: u32 = text[5..7]
            .parse()
            .map_err(|_| format!("bad month in {text:?}"))?;
        let day: u32 = text[8..10]
            .parse()
            .map_err(|_| format!("bad day in {text:?}"))?;
        Day::from_ymd(year, month, day).map_err(|e| format!("{text:?}: {e}"))
    }

    /// Whole days from `earlier` to `self`. Negative when `self` is the earlier of the two.
    pub fn minus_days(self, days: i64) -> Day {
        Day(self.0 - days)
    }

    pub fn days_since(self, earlier: Day) -> i64 {
        self.0 - earlier.0
    }
}

impl fmt::Display for Day {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (y, m, d) = civil_from_days(self.0);
        write!(f, "{y:04}-{m:02}-{d:02}")
    }
}

/// Accepts `T` or a space, then `HH:MM`, then optional seconds, optional fraction and an optional
/// `Z` or `+HH:MM` or `-HH:MM` offset. Anything else is refused, so a malformed timestamp cannot
/// pass for a good one by having its tail quietly ignored.
fn is_time_suffix(tail: &[u8]) -> bool {
    let Some((&sep, rest)) = tail.split_first() else {
        return false;
    };
    if sep != b'T' && sep != b' ' {
        return false;
    }
    let hm = rest.len() >= 5
        && rest[2] == b':'
        && rest[..2].iter().all(u8::is_ascii_digit)
        && rest[3..5].iter().all(u8::is_ascii_digit);
    if !hm {
        return false;
    }
    let mut tail = &rest[5..];
    if let Some((&b':', after)) = tail.split_first() {
        if after.len() < 2 || !after[..2].iter().all(u8::is_ascii_digit) {
            return false;
        }
        tail = &after[2..];
    }
    if let Some((&b'.', after)) = tail.split_first() {
        let digits = after.iter().take_while(|b| b.is_ascii_digit()).count();
        if digits == 0 {
            return false;
        }
        tail = &after[digits..];
    }
    match tail {
        [] | [b'Z'] => true,
        [b'+' | b'-', h1, h2, b':', m1, m2] => [h1, h2, m1, m2].iter().all(|b| b.is_ascii_digit()),
        _ => false,
    }
}

fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        2 if is_leap(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Howard Hinnant's civil-to-days algorithm. Integer only, valid for the whole range of `i64`
/// years that matter here.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let mp = (i64::from(month) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The inverse of `days_from_civil`.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_is_day_zero() {
        assert_eq!(Day::from_ymd(1970, 1, 1), Ok(Day(0)));
    }

    #[test]
    fn known_distance_matches_python_date_subtraction() {
        // 2026-12-17 minus 2026-09-18 is 90 days, the same answer Python date subtraction gives.
        let today = Day::parse("2026-12-17").unwrap();
        let published = Day::parse("2026-09-18T23:56:03Z").unwrap();
        assert_eq!(today.days_since(published), 90);
        assert_eq!(
            Day::parse("2026-12-17")
                .unwrap()
                .days_since(Day::parse("2026-11-18").unwrap()),
            29
        );
    }

    #[test]
    fn leap_days_are_only_where_the_calendar_has_them() {
        assert!(Day::from_ymd(2024, 2, 29).is_ok());
        assert!(Day::from_ymd(2000, 2, 29).is_ok());
        assert!(Day::from_ymd(2100, 2, 29).is_err());
        assert!(Day::from_ymd(2026, 2, 29).is_err());
    }

    #[test]
    fn impossible_dates_are_refused_not_rolled_over() {
        assert!(Day::from_ymd(2026, 13, 1).is_err());
        assert!(Day::from_ymd(2026, 0, 1).is_err());
        assert!(Day::from_ymd(2026, 4, 31).is_err());
        assert!(Day::from_ymd(2026, 4, 0).is_err());
    }

    #[test]
    fn round_trip_holds_across_many_centuries() {
        // From the epoch on: a negative year would print with a sign, which the four digit
        // reader refuses by design.
        let mut d = 0_i64;
        while d < 200_000 {
            let text = Day(d).to_string();
            assert_eq!(Day::parse(&text), Ok(Day(d)), "{text}");
            d += 97;
        }
    }

    #[test]
    fn timestamps_of_every_shape_resolve_to_their_day() {
        let want = Day::parse("2026-09-18").unwrap();
        for text in [
            "2026-09-18",
            "2026-09-18T23:56:03Z",
            "2026-09-18T23:56:03",
            "2026-09-18T23:56:03.123Z",
            "2026-09-18T00:00+01:00",
            "2026-09-18 12:00:00-05:30",
            "2026-09-18T12:00:00.5",
        ] {
            assert_eq!(Day::parse(text), Ok(want), "{text}");
        }
    }

    #[test]
    fn every_way_a_date_can_be_misshapen_is_refused() {
        for text in [
            "2026/12/17",
            "2026-12/17",
            "2026-1217-",
            "2026-12-1x",
            "x026-12-17",
            "2026-x2-17",
            "2026-1-1",
            "2026-12-17Tx",
            "2026-12-17T",
            "2026-12-17Q12:00",
            "2026-12-17T12-00",
            "2026-12-17Tx2:00",
            "2026-12-17T12:00:6",
            "2026-12-17T12:00:xx",
            "2026-12-17T12:00.",
            "2026-12-17T12:00.x",
            "2026-12-17T12:00+0100",
            "2026-12-17T12:00+01:0x",
            "2026-12-17T12:00X",
        ] {
            assert!(Day::parse(text).is_err(), "{text} should be refused");
        }
    }

    #[test]
    fn every_legal_time_suffix_resolves_to_its_day() {
        for text in [
            "2026-12-17",
            "2026-12-17T12:00",
            "2026-12-17 12:00",
            "2026-12-17T12:00:30",
            "2026-12-17T12:00.5",
            "2026-12-17T12:00:30.123",
            "2026-12-17T12:00Z",
            "2026-12-17T12:00+01:00",
            "2026-12-17T12:00:30.5-05:30",
        ] {
            assert_eq!(
                Day::parse(text).unwrap(),
                Day::from_ymd(2026, 12, 17).unwrap(),
                "{text}"
            );
        }
        assert!(!is_time_suffix(b""));
    }

    #[test]
    fn the_civil_calendar_round_trips_across_the_year_zero_boundary() {
        for days in (-1_000_000_i64..1_000_000).step_by(7) {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days, "{y}-{m}-{d}");
        }
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        assert_eq!(civil_from_days(-719_468), (0, 3, 1));
    }

    #[test]
    fn malformed_dates_are_refused() {
        for text in [
            "",
            "2026-9-18",
            "2026/09/18",
            "20260918xx",
            "2026-09-18X",
            "2026-09-18T2356",
            "2026-09-18T23:56:0",
            "2026-09-18T23:56:03.",
            "2026-09-18T23:56:03+0100",
            "2026-09-18T23:56:03Zjunk",
            "2026-02-30",
            "abcd-09-18",
            "2026-0a-18",
        ] {
            assert!(Day::parse(text).is_err(), "{text:?} should be refused");
        }
    }

    #[test]
    fn display_is_zero_padded_iso() {
        assert_eq!(Day::from_ymd(2026, 3, 7).unwrap().to_string(), "2026-03-07");
    }

    #[test]
    fn ordering_follows_the_calendar() {
        assert!(Day::parse("2026-01-01").unwrap() < Day::parse("2026-01-02").unwrap());
    }
}
