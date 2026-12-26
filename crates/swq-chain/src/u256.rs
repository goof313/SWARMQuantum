//! Minimal 256-bit unsigned integer, just enough for difficulty retargeting.
//! Big-endian byte order on the wire, four u64 limbs internally (limb 0 = most
//! significant), so comparison against a hash is a plain byte comparison.

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct U256(pub [u64; 4]);

impl U256 {
    pub const ZERO: U256 = U256([0; 4]);
    pub const MAX: U256 = U256([u64::MAX; 4]);

    pub fn from_be_bytes(b: &[u8; 32]) -> Self {
        let mut limbs = [0u64; 4];
        for (i, limb) in limbs.iter_mut().enumerate() {
            let mut v = [0u8; 8];
            v.copy_from_slice(&b[i * 8..i * 8 + 8]);
            *limb = u64::from_be_bytes(v);
        }
        U256(limbs)
    }

    pub fn to_be_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.0[i].to_be_bytes());
        }
        out
    }

    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|&l| l == 0)
    }

    /// Multiply by a small scalar, saturating at MAX.
    pub fn mul_u64(self, m: u64) -> U256 {
        if m == 0 {
            return U256::ZERO;
        }
        let mut out = [0u64; 4];
        let mut carry: u128 = 0;
        for i in (0..4).rev() {
            let prod = self.0[i] as u128 * m as u128 + carry;
            out[i] = prod as u64;
            carry = prod >> 64;
        }
        if carry > 0 {
            return U256::MAX;
        }
        U256(out)
    }

    /// Divide by a small scalar. Division by zero yields MAX.
    pub fn div_u64(self, d: u64) -> U256 {
        if d == 0 {
            return U256::MAX;
        }
        let mut out = [0u64; 4];
        let mut rem: u128 = 0;
        for i in 0..4 {
            let cur = (rem << 64) | self.0[i] as u128;
            out[i] = (cur / d as u128) as u64;
            rem = cur % d as u128;
        }
        U256(out)
    }

    /// Expected number of attempts per solution at this target, i.e.
    /// `2^256 / (target + 1)`, clamped into a u128.
    pub fn work_from_target(self) -> u128 {
        if self.is_zero() {
            return u128::MAX;
        }
        let bytes = self.to_be_bytes();
        // Index of the most significant non-zero byte.
        let mut lead = 32usize;
        for (i, b) in bytes.iter().enumerate() {
            if *b != 0 {
                lead = i;
                break;
            }
        }
        if lead >= 32 {
            return u128::MAX;
        }
        // target ~ top * 2^(8*(31-lead)), so 2^256/target ~ 2^(8+8*lead)/top.
        let shift = 8u32 + 8u32 * lead as u32;
        if shift >= 127 {
            return u128::MAX;
        }
        let top = bytes[lead] as u128;
        (1u128 << shift) / top.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(bytes: [u8; 32]) -> U256 {
        U256::from_be_bytes(&bytes)
    }

    #[test]
    fn work_matches_expectation() {
        // 0x0000FF... means roughly 2^24/255 attempts.
        let mut b = [0xFFu8; 32];
        b[0] = 0;
        b[1] = 0;
        b[2] = 0xFF;
        let w = t(b).work_from_target();
        assert!(w > 60_000 && w < 70_000, "got {}", w);

        // One byte harder is 256x more work.
        let mut c = [0xFFu8; 32];
        c[0] = 0;
        c[1] = 0;
        c[2] = 0x00;
        c[3] = 0xFF;
        let w2 = t(c).work_from_target();
        assert!(w2 / w > 200 && w2 / w < 300, "ratio {}", w2 / w);
    }

    #[test]
    fn mul_div_roundtrip() {
        let mut b = [0u8; 32];
        b[16] = 0x12;
        b[17] = 0x34;
        let v = t(b);
        assert_eq!(v.mul_u64(7).div_u64(7), v);
    }

    #[test]
    fn mul_saturates() {
        assert_eq!(U256::MAX.mul_u64(2), U256::MAX);
    }
}
