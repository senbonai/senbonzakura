// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The opcode walker: the Rust twin of `picklescan._Walk` and `_scan_stream`. It tracks which
//! names a pickle would import, using the same two-slot stack model and memo as the Python code,
//! so a name built through a `GET` or a `STACK_GLOBAL` resolves the same way on both sides.

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::time::Instant;

use crate::caps::{self, Limits};
use crate::genops::{self, Arg, Capped, Cat, Op};

const EXT_PLACEHOLDER: &str = "<an import from the extension registry>";
const STACK_PLACEHOLDER: &str = "<an import whose name is worked out while loading>";
const HINT_CHARS: [char; 9] = [':', '/', '\\', '|', ';', '&', '$', '`', '@'];

pub struct Walk {
    /// Every name a `GLOBAL`, `INST`, `STACK_GLOBAL` or extension opcode would import.
    pub imports: BTreeSet<String>,
    pub ops: u64,
    /// How many STOP opcodes were reached. Zero means the stream never finished.
    pub ended: u64,
    pub called: bool,
    /// The stream stopped at an opcode boundary with no STOP, which is the Python "exhausted" case.
    pub exhausted: bool,
    pub timed_out: bool,
    pub over_ops: bool,
    /// The distinct-import cap was reached and the walk stopped. Rust-only; see `caps::MAX_DISTINCT_IMPORTS`.
    pub too_many_imports: bool,
    pub hit_cap: bool,
    /// A value, line or memo slot was too large to keep, so it was skipped or dropped. Rust-only; see
    /// `caps::MAX_MEMO_ENTRIES` and `genops::WINDOW`.
    pub oversize: bool,
    pub strings: Vec<String>,
    /// The opcode names read, in order, up to `caps::MAX_SHAPE_OPS`. Their digest is the payload's
    /// shape, which a re-upload keeps and an edited operand does not change.
    pub shape_ops: Vec<&'static str>,
    recent: [Option<Rc<str>>; 2],
    memo: HashMap<String, Option<Rc<str>>>,
    memo_text: usize,
    import_bytes: usize,
    deadline: Instant,
    limits: Limits,
}

impl Walk {
    pub fn new(deadline: Instant, limits: Limits) -> Self {
        Self {
            imports: BTreeSet::new(),
            ops: 0,
            ended: 0,
            called: false,
            exhausted: false,
            timed_out: false,
            over_ops: false,
            too_many_imports: false,
            hit_cap: false,
            oversize: false,
            strings: Vec::new(),
            shape_ops: Vec::new(),
            recent: [None, None],
            memo: HashMap::new(),
            memo_text: 0,
            import_bytes: 0,
            deadline,
            limits,
        }
    }

    /// True when some bound stopped the walk early, so the answer may be incomplete.
    pub fn incomplete(&self) -> bool {
        self.timed_out || self.over_ops || self.hit_cap || self.too_many_imports || self.oversize
    }

    /// Stores a memo slot, keeping the memo within its bounds. A slot that does not fit is stored
    /// empty and the walk is flagged, so the answer is unverified rather than wrong.
    fn memorise(&mut self, key: String, value: Option<Rc<str>>) {
        if !self.memo.contains_key(&key) && self.memo.len() >= caps::MAX_MEMO_ENTRIES {
            self.oversize = true;
            return;
        }
        let value = match value {
            Some(text) if self.memo_text + text.len() <= caps::MAX_MEMO_TEXT_BYTES => {
                self.memo_text += text.len();
                Some(text)
            }
            Some(_) => {
                self.oversize = true;
                None
            }
            None => None,
        };
        self.memo.insert(key, value);
    }

    fn run(&mut self, s: &mut Capped<'_>) {
        loop {
            let code = s.read(1);
            let Some(&code) = code.first() else {
                self.exhausted = true;
                return;
            };
            let (Some(op), Some(name)) = (genops::lookup(code), genops::name_of(code)) else {
                return;
            };
            let Ok(arg) = genops::read_arg(op.kind, s) else {
                return;
            };
            self.ops += 1;
            if self.ops > self.limits.max_ops {
                self.over_ops = true;
                return;
            }
            if self.ops % caps::DEADLINE_EVERY_OPS == 0 && Instant::now() > self.deadline {
                self.timed_out = true;
                return;
            }
            if self.shape_ops.len() < caps::MAX_SHAPE_OPS {
                self.shape_ops.push(name);
            }
            self.step(op, arg);
            if op.cat == Cat::Stop {
                self.ended += 1;
                return;
            }
            if self.too_many_imports {
                return;
            }
        }
    }

    fn step(&mut self, op: Op, arg: Arg) {
        if op.calls {
            self.called = true;
        }
        match op.cat {
            Cat::Neutral => {}
            Cat::Memoize => {
                let key = self.memo.len().to_string();
                let value = self.recent[1].clone();
                self.memorise(key, value);
            }
            Cat::Put => {
                if let Arg::Key(key) = arg {
                    let value = self.recent[1].clone();
                    self.memorise(key, value);
                }
            }
            Cat::Text => match arg {
                Arg::Text(text) => {
                    self.keep(&text);
                    self.push(Some(text));
                }
                _ => self.push(None),
            },
            Cat::Bytes => {
                if let Arg::Blob(text) = arg {
                    self.keep(&text);
                }
                self.push(None);
            }
            Cat::Get => {
                let value = match arg {
                    Arg::Key(key) => self.memo.get(&key).cloned().flatten(),
                    _ => None,
                };
                self.push(value);
            }
            Cat::Global | Cat::Inst => {
                if let Arg::Text(name) = &arg {
                    self.add_import(name.replacen(' ', ".", 1));
                }
                self.push(None);
            }
            Cat::StackGlobal => {
                let name = match (&self.recent[0], &self.recent[1]) {
                    (Some(module), Some(attr)) => format!("{module}.{attr}"),
                    _ => STACK_PLACEHOLDER.to_string(),
                };
                self.add_import(name);
                self.push(None);
            }
            Cat::Ext => {
                self.add_import(EXT_PLACEHOLDER.to_string());
                self.push(None);
            }
            Cat::Plain | Cat::Stop => self.push(None),
        }
    }

    fn add_import(&mut self, name: String) {
        if self.imports.contains(&name) {
            return;
        }
        if self.imports.len() >= self.limits.max_distinct_imports
            || self.import_bytes + name.len() > caps::MAX_IMPORT_BYTES
        {
            self.too_many_imports = true;
            return;
        }
        self.import_bytes += name.len();
        self.imports.insert(name);
    }

    fn push(&mut self, value: Option<Rc<str>>) {
        let previous = self.recent[1].take();
        self.recent = [previous, value];
    }

    /// Keeps a string that has the punctuation an address or a command needs, as the Python rule does.
    fn keep(&mut self, text: &str) {
        if self.strings.len() >= caps::MAX_STRINGS {
            return;
        }
        if text.chars().take(4).count() < 4 {
            return;
        }
        let head: String = text.chars().take(caps::MAX_STRING_CHARS).collect();
        if head.chars().any(|c| HINT_CHARS.contains(&c)) {
            self.strings.push(head);
        }
    }
}

/// Walks up to `streams` pickles back to back, as `_scan_stream` does. A second pickle is read only
/// when the first ended cleanly and the budget was not spent.
pub fn scan_stream(
    capped: &mut Capped<'_>,
    deadline: Instant,
    streams: usize,
    limits: Limits,
) -> Walk {
    let mut total = Walk::new(deadline, limits);
    for i in 0..streams {
        let mut walk = Walk::new(deadline, limits);
        walk.run(capped);
        for name in std::mem::take(&mut walk.imports) {
            total.add_import(name);
        }
        total.ops += walk.ops;
        total.ended += walk.ended;
        total.called |= walk.called;
        let shape_room = caps::MAX_SHAPE_OPS.saturating_sub(total.shape_ops.len());
        total
            .shape_ops
            .extend(walk.shape_ops.iter().take(shape_room).copied());
        let room = caps::MAX_STRINGS.saturating_sub(total.strings.len());
        total.strings.extend(walk.strings.into_iter().take(room));
        if i == 0 {
            total.exhausted = walk.exhausted;
        }
        total.timed_out |= walk.timed_out;
        total.over_ops |= walk.over_ops;
        total.too_many_imports |= walk.too_many_imports;
        total.oversize |= walk.oversize;
        if walk.ended == 0 || capped.hit_cap {
            break;
        }
    }
    total.hit_cap = capped.hit_cap;
    total.oversize |= capped.oversize;
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_pickle_that_memoises_past_the_slot_bound_is_flagged_not_held() {
        let mut data = vec![0x80u8, 0x02];
        data.extend(std::iter::repeat(0x94u8).take(caps::MAX_MEMO_ENTRIES + 1));
        data.push(b'.');
        let deadline = Instant::now() + Duration::from_secs(60);
        let walk = scan_stream(
            &mut Capped::new(&data, 1 << 30),
            deadline,
            1,
            Limits::default(),
        );
        assert!(walk.oversize);
        assert!(walk.incomplete());
    }
}
