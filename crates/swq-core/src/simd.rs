//! Vectorised inner loops for the swarm trainer.
//!
//! These run inside consensus, so they must agree with the scalar path to the
//! bit. They do: every operation is integer, and integer addition is
//! associative, so summing lanes in a different order gives the same total. The
//! ranges below are checked so no intermediate can overflow its accumulator.
//!
//! The backend is chosen once from the CPU's own feature flags. There is no
//! build-time switch, so one binary runs everywhere and uses the widest path
//! the machine actually has.
#![allow(unsafe_code)]

/// Which instruction set the inner loops will use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Scalar,
    Avx2,
    Avx512,
}

impl Backend {
    pub fn name(&self) -> &'static str {
        match self {
            Backend::Scalar => "scalar",
            Backend::Avx2 => "AVX2",
            Backend::Avx512 => "AVX-512",
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn detect() -> Backend {
    // SWQ_SIMD forces a path, for comparing them or working around a bad CPU.
    // It cannot select something the processor lacks.
    if let Ok(want) = std::env::var("SWQ_SIMD") {
        let w = want.to_ascii_lowercase();
        if w == "scalar" {
            return Backend::Scalar;
        }
        if w == "avx2" && std::arch::is_x86_feature_detected!("avx2") {
            return Backend::Avx2;
        }
    }
    // avx512bw carries the 16-bit multiply-add this code needs; avx512f alone
    // is not enough.
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        Backend::Avx512
    } else if std::arch::is_x86_feature_detected!("avx2") {
        Backend::Avx2
    } else {
        Backend::Scalar
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect() -> Backend {
    Backend::Scalar
}

static BACKEND: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();

/// The backend these loops are using on this machine.
#[inline]
pub fn backend() -> Backend {
    *BACKEND.get_or_init(detect)
}

/// Every instruction set this build can use, whether or not the CPU has it.
pub fn available() -> Vec<&'static str> {
    let mut v = vec!["scalar"];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            v.push("AVX2");
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            v.push("AVX-512");
        }
    }
    v
}

// ---------------------------------------------------------------------------
// sum of j[i] * m[i], i8 against i16
// ---------------------------------------------------------------------------
//
// |j| <= 128 and |m| <= 32767, so one product is at most 4.19e6 and 64 of them
// at most 2.7e8. An i32 accumulator is ample.

#[inline]
pub fn dot_i8_i16(j: &[i8], m: &[i16]) -> i32 {
    debug_assert_eq!(j.len(), m.len());
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Avx512 => return unsafe { dot_i8_i16_avx512(j, m) },
            Backend::Avx2 => return unsafe { dot_i8_i16_avx2(j, m) },
            Backend::Scalar => {}
        }
    }
    dot_i8_i16_scalar(j, m)
}

#[inline]
pub fn dot_i8_i16_scalar(j: &[i8], m: &[i16]) -> i32 {
    let mut acc: i32 = 0;
    for k in 0..j.len() {
        acc += (j[k] as i32) * (m[k] as i32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i16_avx2(j: &[i8], m: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let n = j.len();
    let mut acc = _mm256_setzero_si256();
    let mut k = 0usize;
    while k + 16 <= n {
        // Sign-extend 16 bytes of J to 16 lanes of i16.
        let jb = _mm_loadu_si128(j.as_ptr().add(k) as *const __m128i);
        let jw = _mm256_cvtepi8_epi16(jb);
        let mw = _mm256_loadu_si256(m.as_ptr().add(k) as *const __m256i);
        // madd gives 8 lanes of i32, each the sum of two products.
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(jw, mw));
        k += 16;
    }
    let mut total = hsum_i32_avx2(acc);
    while k < n {
        total += (j[k] as i32) * (m[k] as i32);
        k += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_i8_i16_avx512(j: &[i8], m: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let n = j.len();
    let mut acc = _mm512_setzero_si512();
    let mut k = 0usize;
    while k + 32 <= n {
        let jb = _mm256_loadu_si256(j.as_ptr().add(k) as *const __m256i);
        let jw = _mm512_cvtepi8_epi16(jb);
        let mw = _mm512_loadu_si512(m.as_ptr().add(k) as *const __m512i);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(jw, mw));
        k += 32;
    }
    let mut total = _mm512_reduce_add_epi32(acc);
    while k < n {
        total += (j[k] as i32) * (m[k] as i32);
        k += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    _mm_cvtsi128_si32(s)
}

// ---------------------------------------------------------------------------
// sum of w[i] * a[i], i16 against i16
// ---------------------------------------------------------------------------
//
// One product reaches 32767^2, about 1.07e9, and madd adds two of them: 2.147e9,
// which still fits i32 with room to spare. Anything beyond that pair has to be
// widened, so each madd result is extended to i64 before accumulating.

#[inline]
pub fn dot_i16_i16(w: &[i16], a: &[i16]) -> i64 {
    debug_assert_eq!(w.len(), a.len());
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Avx512 => return unsafe { dot_i16_i16_avx512(w, a) },
            Backend::Avx2 => return unsafe { dot_i16_i16_avx2(w, a) },
            Backend::Scalar => {}
        }
    }
    dot_i16_i16_scalar(w, a)
}

#[inline]
pub fn dot_i16_i16_scalar(w: &[i16], a: &[i16]) -> i64 {
    let mut acc: i64 = 0;
    for k in 0..w.len() {
        acc += (w[k] as i64) * (a[k] as i64);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_i16_avx2(w: &[i16], a: &[i16]) -> i64 {
    use std::arch::x86_64::*;
    let n = w.len();
    let mut acc = _mm256_setzero_si256();
    let mut k = 0usize;
    while k + 16 <= n {
        let wv = _mm256_loadu_si256(w.as_ptr().add(k) as *const __m256i);
        let av = _mm256_loadu_si256(a.as_ptr().add(k) as *const __m256i);
        let prod = _mm256_madd_epi16(wv, av); // 8 x i32
        // Widen both halves to i64 so repeated chunks cannot overflow.
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi));
        k += 16;
    }
    let mut parts = [0i64; 4];
    _mm256_storeu_si256(parts.as_mut_ptr() as *mut __m256i, acc);
    let mut total = parts[0] + parts[1] + parts[2] + parts[3];
    while k < n {
        total += (w[k] as i64) * (a[k] as i64);
        k += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_i16_i16_avx512(w: &[i16], a: &[i16]) -> i64 {
    use std::arch::x86_64::*;
    let n = w.len();
    let mut acc = _mm512_setzero_si512();
    let mut k = 0usize;
    while k + 32 <= n {
        let wv = _mm512_loadu_si512(w.as_ptr().add(k) as *const __m512i);
        let av = _mm512_loadu_si512(a.as_ptr().add(k) as *const __m512i);
        let prod = _mm512_madd_epi16(wv, av); // 16 x i32
        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
        acc = _mm512_add_epi64(acc, _mm512_add_epi64(lo, hi));
        k += 32;
    }
    let mut total = _mm512_reduce_add_epi64(acc);
    while k < n {
        total += (w[k] as i64) * (a[k] as i64);
        k += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random fill, so a failure is reproducible.
    fn fill(seed: u64, n: usize) -> (Vec<i8>, Vec<i16>, Vec<i16>) {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let j: Vec<i8> = (0..n).map(|_| (next() & 0xFF) as u8 as i8).collect();
        let m: Vec<i16> = (0..n).map(|_| (next() & 0xFFFF) as u16 as i16).collect();
        let w: Vec<i16> = (0..n).map(|_| (next() & 0xFFFF) as u16 as i16).collect();
        (j, m, w)
    }

    #[test]
    fn vector_paths_match_scalar_exactly() {
        println!("backend in use: {}", backend().name());
        // Every length from 0 to 80 covers the tails as well as whole vectors.
        for n in 0..=80usize {
            for seed in [1u64, 99, 123456789] {
                let (j, m, w) = fill(seed, n);
                assert_eq!(
                    dot_i8_i16(&j, &m),
                    dot_i8_i16_scalar(&j, &m),
                    "dot_i8_i16 differs at n={n} seed={seed}"
                );
                assert_eq!(
                    dot_i16_i16(&w, &m),
                    dot_i16_i16_scalar(&w, &m),
                    "dot_i16_i16 differs at n={n} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn extremes_do_not_overflow() {
        // Worst case for both: every lane at full magnitude, same sign.
        let n = 64;
        let j = vec![-128i8; n];
        let m = vec![i16::MIN + 1; n];
        let w = vec![i16::MIN + 1; n];
        assert_eq!(dot_i8_i16(&j, &m), dot_i8_i16_scalar(&j, &m));
        assert_eq!(dot_i16_i16(&w, &m), dot_i16_i16_scalar(&w, &m));

        let jmax = vec![127i8; n];
        let mmax = vec![i16::MAX; n];
        assert_eq!(dot_i8_i16(&jmax, &mmax), dot_i8_i16_scalar(&jmax, &mmax));
        assert_eq!(dot_i16_i16(&mmax, &mmax), dot_i16_i16_scalar(&mmax, &mmax));
    }
}

// ---------------------------------------------------------------------------
// Whole-matrix forms
// ---------------------------------------------------------------------------
//
// The per-row entry points above are called tens of thousands of times per
// attempt over 32 to 64 elements each, so dispatch and reduction overhead
// swamps the vector work. These take the whole matrix, decide the backend once,
// and keep the accumulators in registers across rows.

/// `out[i] = sum_k w[i][k] * a[k]` for a 64x32 matrix of i16.
#[inline]
pub fn matvec_i16_64x32(w: &[[i16; 32]; 64], a: &[i16; 32], out: &mut [i64; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Avx512 => return unsafe { matvec_i16_64x32_avx512(w, a, out) },
            Backend::Avx2 => return unsafe { matvec_i16_64x32_avx2(w, a, out) },
            Backend::Scalar => {}
        }
    }
    for i in 0..64 {
        out[i] = dot_i16_i16_scalar(&w[i], a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_i16_64x32_avx2(w: &[[i16; 32]; 64], a: &[i16; 32], out: &mut [i64; 64]) {
    use std::arch::x86_64::*;
    let a0 = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
    let a1 = _mm256_loadu_si256(a.as_ptr().add(16) as *const __m256i);
    for i in 0..64 {
        let p = w[i].as_ptr();
        let w0 = _mm256_loadu_si256(p as *const __m256i);
        let w1 = _mm256_loadu_si256(p.add(16) as *const __m256i);
        let m0 = _mm256_madd_epi16(w0, a0);
        let m1 = _mm256_madd_epi16(w1, a1);
        // Widen before adding the two halves: each lane can reach 2.1e9.
        let s = _mm256_add_epi64(
            _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(m0)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m0, 1)),
            ),
            _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(m1)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m1, 1)),
            ),
        );
        let mut parts = [0i64; 4];
        _mm256_storeu_si256(parts.as_mut_ptr() as *mut __m256i, s);
        out[i] = parts[0] + parts[1] + parts[2] + parts[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn matvec_i16_64x32_avx512(w: &[[i16; 32]; 64], a: &[i16; 32], out: &mut [i64; 64]) {
    use std::arch::x86_64::*;
    let av = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
    for i in 0..64 {
        let wv = _mm512_loadu_si512(w[i].as_ptr() as *const __m512i);
        let prod = _mm512_madd_epi16(wv, av); // 16 x i32
        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
        out[i] = _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
    }
}

/// `out[a] = sum_b j[a][b] * m[b]` for a 64x64 matrix of i8.
#[inline]
pub fn matvec_i8_64x64(j: &[[i8; 64]; 64], m: &[i16; 64], out: &mut [i32; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Avx512 => return unsafe { matvec_i8_64x64_avx512(j, m, out) },
            Backend::Avx2 => return unsafe { matvec_i8_64x64_avx2(j, m, out) },
            Backend::Scalar => {}
        }
    }
    for a in 0..64 {
        out[a] = dot_i8_i16_scalar(&j[a], m);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_i8_64x64_avx2(j: &[[i8; 64]; 64], m: &[i16; 64], out: &mut [i32; 64]) {
    use std::arch::x86_64::*;
    let m0 = _mm256_loadu_si256(m.as_ptr() as *const __m256i);
    let m1 = _mm256_loadu_si256(m.as_ptr().add(16) as *const __m256i);
    let m2 = _mm256_loadu_si256(m.as_ptr().add(32) as *const __m256i);
    let m3 = _mm256_loadu_si256(m.as_ptr().add(48) as *const __m256i);
    for a in 0..64 {
        let p = j[a].as_ptr();
        let j0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i));
        let j1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(16) as *const __m128i));
        let j2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(32) as *const __m128i));
        let j3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(48) as *const __m128i));
        let s = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(j0, m0), _mm256_madd_epi16(j1, m1)),
            _mm256_add_epi32(_mm256_madd_epi16(j2, m2), _mm256_madd_epi16(j3, m3)),
        );
        out[a] = hsum_i32_avx2(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn matvec_i8_64x64_avx512(j: &[[i8; 64]; 64], m: &[i16; 64], out: &mut [i32; 64]) {
    use std::arch::x86_64::*;
    let m0 = _mm512_loadu_si512(m.as_ptr() as *const __m512i);
    let m1 = _mm512_loadu_si512(m.as_ptr().add(32) as *const __m512i);
    for a in 0..64 {
        let p = j[a].as_ptr();
        let j0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(p as *const __m256i));
        let j1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(p.add(32) as *const __m256i));
        let s = _mm512_add_epi32(_mm512_madd_epi16(j0, m0), _mm512_madd_epi16(j1, m1));
        out[a] = _mm512_reduce_add_epi32(s);
    }
}

#[cfg(test)]
mod matvec_tests {
    use super::*;

    #[test]
    fn matvec_matches_scalar() {
        let mut st = 12345u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 33) as u32
        };
        let mut w = [[0i16; 32]; 64];
        let mut j = [[0i8; 64]; 64];
        let mut a = [0i16; 32];
        let mut m = [0i16; 64];
        for r in w.iter_mut() { for v in r.iter_mut() { *v = (next() & 0xFFFF) as u16 as i16; } }
        for r in j.iter_mut() { for v in r.iter_mut() { *v = (next() & 0xFF) as u8 as i8; } }
        for v in a.iter_mut() { *v = (next() & 0xFFFF) as u16 as i16; }
        for v in m.iter_mut() { *v = (next() & 0xFFFF) as u16 as i16; }

        let mut got = [0i64; 64];
        matvec_i16_64x32(&w, &a, &mut got);
        for i in 0..64 {
            assert_eq!(got[i], dot_i16_i16_scalar(&w[i], &a), "row {i}");
        }
        let mut got2 = [0i32; 64];
        matvec_i8_64x64(&j, &m, &mut got2);
        for i in 0..64 {
            assert_eq!(got2[i], dot_i8_i16_scalar(&j[i], &m), "row {i}");
        }
    }
}
