//! SWARMQuantum proof-of-work core: Swarm Proof-of-Training (SPoT).
//!
//! The work is a *variational neural annealing* run: a swarm of 7 tiny networks
//! ("nanos") is trained, by exact fixed-point gradient descent, to drive down the
//! energy of a block-specific quantum-inspired Ising Hamiltonian. A block is found
//! when the swarm reaches a spin configuration whose true energy is at or below the
//! block's target energy.
//!
//! Two properties make this consensus-safe:
//!   * The winning condition is ENERGY, not weight norm. Degenerate weights (all
//!     zero, random, tiny) produce HIGH energy, so there is no shortcut that skips
//!     the optimization.
//!   * Every arithmetic operation is integer fixed-point, so a run is bit-identical
//!     on any CPU or GPU. Verification is one exact re-run, not a ZK proof.
#![deny(unsafe_code)]

mod tanh_lut;
pub mod simd;
pub use tanh_lut::{TANH_LUT, TANH_LUT_LEN};

/// Fixed-point fractional bits (Q15).
pub const Q: u32 = 15;
/// 1.0 in Q15.
pub const ONE: i64 = 1 << Q;

/// Number of spins in the Hamiltonian. Chosen so a configuration is exactly one u64.
pub const N_SPINS: usize = 64;
/// Swarm size. Seven, per the design.
pub const NANOS: usize = 7;
/// Latent input width of each nano.
pub const LATENT: usize = 8;
/// Hidden width of each nano.
pub const HIDDEN: usize = 32;
/// Gradient-descent steps per attempt.
pub const STEPS: usize = 24;
/// Swarm resynchronisation interval, in steps.
pub const SYNC_INTERVAL: usize = 6;
/// Learning rate, as a right shift applied to raw integer gradients.
pub const LR_SHIFT: u32 = 14;

/// Parameters per nano: W1 + b1 + W2 + b2.
pub const NANO_PARAMS: usize = HIDDEN * LATENT + HIDDEN + N_SPINS * HIDDEN + N_SPINS;
/// Parameters across the whole swarm.
pub const SWARM_PARAMS: usize = NANO_PARAMS * NANOS;

/// Deterministic fixed-point hyperbolic tangent, Q15 in and out.
///
/// Piecewise-linear over a baked 513-entry table covering `[0, 4)`; saturating
/// beyond. Integer-only, so identical on every target.
#[inline]
pub fn tanh_q15(x: i64) -> i64 {
    let neg = x < 0;
    let a = if neg { -x } else { x };
    let v = if a >= 131_072 {
        32_767
    } else {
        let idx = (a >> 8) as usize;
        let frac = a & 0xFF;
        let lo = TANH_LUT[idx] as i64;
        let hi = TANH_LUT[idx + 1] as i64;
        lo + (((hi - lo) * frac) >> 8)
    };
    if neg { -v } else { v }
}

/// Derivative of `tanh` expressed from its output: `1 - m^2`, Q15.
#[inline]
pub fn dtanh_q15(m: i64) -> i64 {
    ONE - ((m * m) >> Q)
}

/// Counter-based PRNG (splitmix64). Chosen over an extendable hash output so the
/// GPU kernel can reproduce weight initialisation exactly with a few integer ops
/// instead of a full hash implementation per attempt.
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Draw a weight in the responsive region of tanh: +/- ONE/4.
    #[inline]
    pub fn next_weight(&mut self) -> i16 {
        let v = (self.next_u64() >> 48) as u16 as i16;
        (v >> 2) as i16
    }
}


/// Rolling integer digest of a training trajectory.
///
/// This commitment does not need to be collision-resistant: a verifier replays
/// the whole run and compares, so a forged digest is caught outright. Its only
/// job is to make the lottery hash depend on the actual training. Keeping it
/// integer-only means a GPU kernel needs no hash implementation per attempt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TrajDigest {
    pub acc: [u64; 4],
}

impl TrajDigest {
    #[inline]
    pub fn new(seed: u64) -> Self {
        TrajDigest {
            acc: [
                seed ^ 0x6A09_E667_F3BC_C908,
                seed.rotate_left(17) ^ 0xBB67_AE85_84CA_A73B,
                seed.rotate_left(31) ^ 0x3C6E_F372_FE94_F82B,
                seed.rotate_left(47) ^ 0xA54F_F53A_5F1D_36F1,
            ],
        }
    }

    /// Absorb one 64-bit word.
    #[inline]
    pub fn absorb(&mut self, v: u64) {
        let mut x = v ^ self.acc[0];
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        self.acc[0] = self.acc[1].wrapping_add(x);
        self.acc[1] = self.acc[2] ^ x.rotate_left(23);
        self.acc[2] = self.acc[3].wrapping_add(x.rotate_left(41));
        self.acc[3] = x ^ self.acc[0].rotate_left(11);
    }

    /// Finalise to 32 bytes.
    #[inline]
    pub fn finish(mut self) -> [u8; 32] {
        for _ in 0..4 {
            self.absorb(0x9E37_79B9_7F4A_7C15);
        }
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.acc[i].to_le_bytes());
        }
        out
    }
}

/// Fold a 32-byte block seed and a nonce into the 64-bit attempt seed.
#[inline]
pub fn attempt_seed_u64(seed: &[u8; 32], nonce: u64) -> u64 {
    let mut acc: u64 = nonce;
    for i in 0..4 {
        let mut t = [0u8; 8];
        t.copy_from_slice(&seed[i * 8..i * 8 + 8]);
        acc ^= u64::from_le_bytes(t).rotate_left((i * 16) as u32);
    }
    let mut z = acc.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A block's quantum-inspired Ising Hamiltonian:
/// `H(s) = -sum_{i<j} J_ij s_i s_j - sum_i h_i s_i`.
///
/// Derived deterministically from the block seed, so every miner on the network
/// attacks the same problem for a given block, and any verifier can rebuild it.
#[derive(Clone)]
pub struct Hamiltonian {
    /// Symmetric coupling matrix, zero diagonal.
    pub j: [[i8; N_SPINS]; N_SPINS],
    /// Local fields.
    pub h: [i8; N_SPINS],
}

impl Hamiltonian {
    /// Build the Hamiltonian for a block seed.
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        let mut xof = blake3::Hasher::new();
        xof.update(b"SWQ-HAMILTONIAN-v1");
        xof.update(seed);
        let mut reader = xof.finalize_xof();

        let mut j = [[0i8; N_SPINS]; N_SPINS];
        let mut buf = [0u8; 1];
        for a in 0..N_SPINS {
            for b in (a + 1)..N_SPINS {
                reader.fill(&mut buf);
                let v = buf[0] as i8;
                j[a][b] = v;
                j[b][a] = v;
            }
        }
        let mut h = [0i8; N_SPINS];
        for item in h.iter_mut() {
            reader.fill(&mut buf);
            *item = buf[0] as i8;
        }
        Hamiltonian { j, h }
    }

    /// True (integer) energy of a hard spin configuration packed as a u64 bitmask,
    /// where bit `i` set means `s_i = +1` and clear means `s_i = -1`.
    pub fn energy(&self, config: u64) -> i64 {
        let mut s = [0i16; N_SPINS];
        for (i, item) in s.iter_mut().enumerate() {
            *item = if (config >> i) & 1 == 1 { 1 } else { -1 };
        }
        let mut e: i64 = 0;
        for a in 0..N_SPINS {
            let sa = s[a] as i64;
            // Row a against spins b > a, so each pair is counted once.
            let row = crate::simd::dot_i8_i16(&self.j[a][a + 1..], &s[a + 1..]);
            e -= row as i64 * sa;
            e -= (self.h[a] as i64) * sa;
        }
        e
    }

    /// Mean-field energy of a soft configuration (Q15 magnetisations), scaled by ONE.
    pub fn energy_mean_field(&self, m: &[i16; N_SPINS]) -> i64 {
        let mut e: i64 = 0;
        for a in 0..N_SPINS {
            let ma = m[a] as i64;
            for b in (a + 1)..N_SPINS {
                e -= (self.j[a][b] as i64) * ((ma * m[b] as i64) >> Q);
            }
            e -= (self.h[a] as i64) * ma;
        }
        e
    }

    /// Gradient of the mean-field energy with respect to each magnetisation,
    /// pre-scaled by ONE to preserve integer precision.
    /// Gradient of the mean-field energy, pre-scaled by ONE.
    ///
    /// Every term fits in i32: |J| <= 128 and |m| <= 32767, so a row sums to at
    /// most 64 * 128 * 32767, about 2.7e8.
    #[inline]
    fn grad_mean_field(&self, m: &[i16; N_SPINS], out: &mut [i32; N_SPINS]) {
        crate::simd::matvec_i8_64x64(&self.j, m, out);
        for a in 0..N_SPINS {
            out[a] = -out[a] - (self.h[a] as i32) * ONE as i32;
        }
    }
}

/// One tiny network in the swarm.
#[derive(Clone)]
pub struct Nano {
    pub w1: [[i16; LATENT]; HIDDEN],
    pub b1: [i16; HIDDEN],
    pub w2: [[i16; HIDDEN]; N_SPINS],
    pub b2: [i16; N_SPINS],
    /// Base latent vector, before the swarm broadcast is mixed in.
    pub z0: [i16; LATENT],
}

#[inline]
fn clamp_i16(v: i64) -> i16 {
    if v > 32_767 {
        32_767
    } else if v < -32_768 {
        -32_768
    } else {
        v as i16
    }
}

impl Nano {
    /// Initialise from the attempt PRNG.
    fn from_rng(rng: &mut Rng) -> Self {
        let mut w1 = [[0i16; LATENT]; HIDDEN];
        for row in w1.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.next_weight();
            }
        }
        let mut b1 = [0i16; HIDDEN];
        for v in b1.iter_mut() {
            *v = rng.next_weight();
        }
        let mut w2 = [[0i16; HIDDEN]; N_SPINS];
        for row in w2.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.next_weight();
            }
        }
        let mut b2 = [0i16; N_SPINS];
        for v in b2.iter_mut() {
            *v = rng.next_weight();
        }
        let mut z0 = [0i16; LATENT];
        for v in z0.iter_mut() {
            *v = rng.next_weight();
        }
        Nano { w1, b1, w2, b2, z0 }
    }

    /// Forward pass. Returns hidden activations and magnetisations, both Q15.
    fn forward(&self, z: &[i64; LATENT], a1: &mut [i16; HIDDEN], m: &mut [i16; N_SPINS]) {
        for k in 0..HIDDEN {
            let mut acc: i64 = 0;
            for j in 0..LATENT {
                acc += (self.w1[k][j] as i64) * z[j];
            }
            a1[k] = tanh_q15((acc >> Q) + self.b1[k] as i64) as i16;
        }
        // One pass over the whole 64x32 matrix: dispatch happens once.
        let mut pre = [0i64; N_SPINS];
        crate::simd::matvec_i16_64x32(&self.w2, a1, &mut pre);
        for i in 0..N_SPINS {
            m[i] = tanh_q15((pre[i] >> Q) + self.b2[i] as i64) as i16;
        }
    }

    /// Backward pass and in-place SGD update. Integer-exact.
    fn backward_update(
        &mut self,
        z: &[i64; LATENT],
        a1: &[i16; HIDDEN],
        m: &[i16; N_SPINS],
        g_m: &[i32; N_SPINS],
    ) {
        let mut gp2 = [0i64; N_SPINS];
        for i in 0..N_SPINS {
            gp2[i] = ((g_m[i] as i64) * dtanh_q15(m[i] as i64)) >> Q;
        }
        let mut g_a1 = [0i64; HIDDEN];
        for k in 0..HIDDEN {
            let mut acc: i64 = 0;
            for i in 0..N_SPINS {
                acc += (gp2[i] * (self.w2[i][k] as i64)) >> Q;
            }
            g_a1[k] = acc;
        }
        for i in 0..N_SPINS {
            for k in 0..HIDDEN {
                let g = (gp2[i] * a1[k] as i64) >> Q;
                self.w2[i][k] = clamp_i16(self.w2[i][k] as i64 - (g >> LR_SHIFT));
            }
            self.b2[i] = clamp_i16(self.b2[i] as i64 - (gp2[i] >> LR_SHIFT));
        }
        for k in 0..HIDDEN {
            let gp1 = (g_a1[k] * dtanh_q15(a1[k] as i64)) >> Q;
            for j in 0..LATENT {
                let g = (gp1 * z[j]) >> Q;
                self.w1[k][j] = clamp_i16(self.w1[k][j] as i64 - (g >> LR_SHIFT));
            }
            self.b1[k] = clamp_i16(self.b1[k] as i64 - (gp1 >> LR_SHIFT));
        }
    }
}

/// Pack magnetisations into a hard spin configuration bitmask.
#[inline]
pub fn harden(m: &[i16; N_SPINS]) -> u64 {
    let mut c: u64 = 0;
    for i in 0..N_SPINS {
        if m[i] >= 0 {
            c |= 1u64 << i;
        }
    }
    c
}

/// Result of one proof-of-training attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attempt {
    /// Best spin configuration the swarm reached.
    pub solution: u64,
    /// True energy of that configuration.
    pub energy: i64,
    /// Commitment to the whole training trajectory.
    pub traj_root: [u8; 32],
}

/// Derive a block's seed from its header fields (everything except the solution).
pub fn block_seed(
    prev_hash: &[u8; 32],
    merkle_root: &[u8; 32],
    height: u64,
    timestamp: u64,
    target_energy: i64,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"SWQ-BLOCKSEED-v1");
    h.update(prev_hash);
    h.update(merkle_root);
    h.update(&height.to_le_bytes());
    h.update(&timestamp.to_le_bytes());
    h.update(&target_energy.to_le_bytes());
    *h.finalize().as_bytes()
}

/// Run one full proof-of-training attempt for `nonce` against `ham`.
///
/// This is the hash function of the chain. Mining calls it with many nonces;
/// verification calls it exactly once.
pub fn run_attempt(ham: &Hamiltonian, seed: &[u8; 32], nonce: u64) -> Attempt {
    let attempt_seed = attempt_seed_u64(seed, nonce);

    let mut rng = Rng::new(attempt_seed);
    let mut swarm: Vec<Nano> = (0..NANOS).map(|_| Nano::from_rng(&mut rng)).collect();

    let mut traj = TrajDigest::new(attempt_seed);

    let mut best_config: u64 = 0;
    let mut best_energy: i64 = i64::MAX;

    let mut a1 = [0i16; HIDDEN];
    let mut m = [0i16; N_SPINS];
    let mut g_m = [0i32; N_SPINS];

    for step in 0..STEPS {
        let mut step_energies = [0i64; NANOS];
        let mut step_best_config = best_config;
        let mut step_best_energy = i64::MAX;

        for n in 0..NANOS {
            // Latent input: the nano's own base vector, plus a broadcast of the
            // swarm's best configuration so far. This is the swarm coupling.
            let mut z = [0i64; LATENT];
            for (j, zj) in z.iter_mut().enumerate() {
                let chunk = (best_config >> (j * 8)) & 0xFF;
                let mut spin_sum: i64 = 0;
                for bit in 0..8 {
                    spin_sum += if (chunk >> bit) & 1 == 1 { 1 } else { -1 };
                }
                *zj = (swarm[n].z0[j] as i64) + (spin_sum << 9);
            }

            swarm[n].forward(&z, &mut a1, &mut m);
            let config = harden(&m);
            let e_true = ham.energy(config);
            step_energies[n] = e_true;
            if e_true < step_best_energy {
                step_best_energy = e_true;
                step_best_config = config;
            }

            ham.grad_mean_field(&m, &mut g_m);
            swarm[n].backward_update(&z, &a1, &m, &g_m);
        }

        if step_best_energy < best_energy {
            best_energy = step_best_energy;
            best_config = step_best_config;
        }

        // Commit this step of the trajectory.
        traj.absorb(step as u64);
        for e in step_energies.iter() {
            traj.absorb(*e as u64);
        }
        traj.absorb(best_config);

        // Swarm rule: periodically the weakest nano is restarted from the strongest,
        // perturbed, so the swarm explores without losing its best basin.
        if (step + 1) % SYNC_INTERVAL == 0 && step + 1 < STEPS {
            let mut worst = 0usize;
            let mut best_n = 0usize;
            for n in 1..NANOS {
                if step_energies[n] > step_energies[worst] {
                    worst = n;
                }
                if step_energies[n] < step_energies[best_n] {
                    best_n = n;
                }
            }
            if worst != best_n {
                let mut src = swarm[best_n].clone();
                let mut pr = Rng::new(
                    attempt_seed
                        ^ ((step as u64) << 32)
                        ^ ((worst as u64) << 8)
                        ^ 0xA5A5_5A5A_1234_8765,
                );
                for row in src.w2.iter_mut() {
                    for v in row.iter_mut() {
                        let d = (pr.next_weight() as i32) >> 4;
                        *v = clamp_i16(*v as i64 + d as i64);
                    }
                }
                for v in src.z0.iter_mut() {
                    let d = (pr.next_weight() as i32) >> 3;
                    *v = clamp_i16(*v as i64 + d as i64);
                }
                swarm[worst] = src;
            }
        }
    }

    Attempt {
        solution: best_config,
        energy: best_energy,
        traj_root: traj.finish(),
    }
}

/// Verify a submitted solution. Returns true only if the trajectory commitment
/// reproduces exactly and the reached energy meets the target.
pub fn verify_attempt(
    ham: &Hamiltonian,
    seed: &[u8; 32],
    nonce: u64,
    solution: u64,
    traj_root: &[u8; 32],
    target_energy: i64,
) -> bool {
    if ham.energy(solution) > target_energy {
        return false;
    }
    let a = run_attempt(ham, seed, nonce);
    a.solution == solution && &a.traj_root == traj_root && a.energy <= target_energy
}

/// Cheap pre-check used before the full re-run: does the claimed configuration
/// actually meet the target? Costs microseconds and rejects most junk.
pub fn quick_check(ham: &Hamiltonian, solution: u64, target_energy: i64) -> bool {
    ham.energy(solution) <= target_energy
}

// ---------------------------------------------------------------------------
// Difficulty
// ---------------------------------------------------------------------------
//
// A pure energy target cannot carry difficulty on its own: the Hamiltonian has a
// true ground state, so there is a hardest-possible target beyond which no nonce
// can ever win and the chain stops for good. SWARMQuantum therefore splits the
// two jobs:
//
//   * ENERGY GATE  - a protocol constant. It certifies that the submitted run was
//     a real optimisation: degenerate weights score near zero energy and are
//     rejected outright. It is set to pass the large majority of honest runs, so
//     it never becomes the binding constraint.
//   * HASH TARGET  - the difficulty knob. Unbounded and smoothly adjustable, so
//     the network can absorb any amount of hashrate without stalling.
//
// Each attempt costs one full training run, because the hash is taken over the
// trajectory commitment. There is no way to buy lottery tickets more cheaply.

/// Energy an attempt must reach to be considered a genuine optimisation run.
/// Calibrated so honest attempts clear it comfortably while anything that skips
/// the training cannot.
pub const ENERGY_GATE: i64 = -18_000;

/// The lottery hash for an attempt, bound to its trajectory so it cannot be
/// ground independently of the training run.
pub fn pow_hash(traj_root: &[u8; 32], solution: u64, nonce: u64) -> [u8; 32] {
    // Exactly 64 bytes: one BLAKE3 compression, cheap to mirror in a GPU kernel.
    let mut buf = [0u8; 64];
    buf[0..32].copy_from_slice(traj_root);
    buf[32..40].copy_from_slice(&solution.to_le_bytes());
    buf[40..48].copy_from_slice(&nonce.to_le_bytes());
    buf[48..56].copy_from_slice(b"SWQPOWv1");
    // buf[56..64] stays zero as reserved padding.
    *blake3::hash(&buf).as_bytes()
}

/// Big-endian comparison of a 32-byte hash against a 32-byte target.
#[inline]
pub fn hash_meets_target(hash: &[u8; 32], target: &[u8; 32]) -> bool {
    for i in 0..32 {
        match hash[i].cmp(&target[i]) {
            std::cmp::Ordering::Less => return true,
            std::cmp::Ordering::Greater => return false,
            std::cmp::Ordering::Equal => continue,
        }
    }
    true
}

/// Full consensus check for a proof: quality gate, lottery, and exact replay.
pub fn verify_pow(
    ham: &Hamiltonian,
    seed: &[u8; 32],
    nonce: u64,
    solution: u64,
    traj_root: &[u8; 32],
    hash_target: &[u8; 32],
) -> bool {
    // Cheap rejections first.
    if ham.energy(solution) > ENERGY_GATE {
        return false;
    }
    if !hash_meets_target(&pow_hash(traj_root, solution, nonce), hash_target) {
        return false;
    }
    // Exact replay: proves the training actually ran.
    let a = run_attempt(ham, seed, nonce);
    a.solution == solution && &a.traj_root == traj_root
}
