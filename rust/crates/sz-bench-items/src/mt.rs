// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The MT19937 generator as CPython seeds and reads it.
//!
//! CPython's `random.Random(n)` for an integer `n` takes the absolute value of `n`, splits it into
//! 32-bit words least significant first (at least one word, so 0 is the key `[0]`), and runs the
//! reference `init_by_array`. `getrandbits(k)` for `k <= 32` returns the top `k` bits of one 32-bit
//! output. `randbelow` rejects and redraws until its value is below the bound, exactly as CPython's
//! `_randbelow_with_getrandbits` does.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// The generator state, as CPython holds it between calls.
pub struct Mt {
    state: [u32; N],
    index: usize,
}

impl Mt {
    /// The generator CPython builds for `random.Random(seed)` with an integer `seed`.
    pub fn from_int_seed(seed: i128) -> Mt {
        let mut magnitude = seed.unsigned_abs();
        let mut key = Vec::new();
        loop {
            key.push(magnitude as u32);
            magnitude >>= 32;
            if magnitude == 0 {
                break;
            }
        }
        Mt::from_key(&key)
    }

    /// The reference `init_by_array` over a key of 32-bit words. The key must not be empty.
    pub fn from_key(key: &[u32]) -> Mt {
        let mut mt = Mt {
            state: init_genrand(19_650_218),
            index: N,
        };
        let s = &mut mt.state;
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = N.max(key.len());
        while k > 0 {
            let prev = s[i - 1] ^ (s[i - 1] >> 30);
            s[i] = (s[i] ^ prev.wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                s[0] = s[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        let mut k = N - 1;
        while k > 0 {
            let prev = s[i - 1] ^ (s[i - 1] >> 30);
            s[i] = (s[i] ^ prev.wrapping_mul(1_566_083_941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                s[0] = s[N - 1];
                i = 1;
            }
            k -= 1;
        }
        s[0] = 0x8000_0000;
        mt
    }

    /// The next 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.regenerate();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// CPython's `getrandbits(k)` for `1 <= k <= 32`: the top `k` bits of one output.
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        debug_assert!((1..=32).contains(&k));
        self.next_u32() >> (32 - k)
    }

    /// CPython's `_randbelow`: a value in `0..n`, for `n >= 1`, by rejection on `n.bit_length()` bits.
    pub fn randbelow(&mut self, n: usize) -> usize {
        let k = usize::BITS - n.leading_zeros();
        loop {
            let r = self.getrandbits(k) as usize;
            if r < n {
                return r;
            }
        }
    }

    fn regenerate(&mut self) {
        let s = &mut self.state;
        for kk in 0..N - M {
            let y = (s[kk] & UPPER_MASK) | (s[kk + 1] & LOWER_MASK);
            s[kk] = s[kk + M] ^ (y >> 1) ^ mag01(y);
        }
        for kk in N - M..N - 1 {
            let y = (s[kk] & UPPER_MASK) | (s[kk + 1] & LOWER_MASK);
            s[kk] = s[kk + M - N] ^ (y >> 1) ^ mag01(y);
        }
        let y = (s[N - 1] & UPPER_MASK) | (s[0] & LOWER_MASK);
        s[N - 1] = s[M - 1] ^ (y >> 1) ^ mag01(y);
        self.index = 0;
    }
}

fn init_genrand(seed: u32) -> [u32; N] {
    let mut s = [0u32; N];
    s[0] = seed;
    for i in 1..N {
        let prev = s[i - 1];
        s[i] = 1_812_433_253u32
            .wrapping_mul(prev ^ (prev >> 30))
            .wrapping_add(i as u32);
    }
    s
}

fn mag01(y: u32) -> u32 {
    if y & 1 == 0 {
        0
    } else {
        MATRIX_A
    }
}
