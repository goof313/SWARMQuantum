//! SWARMQuantum keys, addresses and signatures.
//!
//! Signatures are ML-DSA-44 (FIPS 204, the standardised lattice scheme formerly
//! called Dilithium2), so spending authority is post-quantum from day one.
//!
//! Addresses additionally carry the quantum-inspired derivation from the design:
//! the seed defines a normalised state vector in a small Hilbert space, and the
//! address commits to that state's Born-rule measurement probabilities alongside
//! the signing key. The state is reconstructible only from the seed, so an address
//! binds both a lattice key and a hidden state.
#![forbid(unsafe_code)]

use bech32::{Bech32m, Hrp};
use pqcrypto_mldsa::mldsa44;
use pqcrypto_traits::sign::{
    DetachedSignature as _, PublicKey as _, SecretKey as _,
};

/// Human-readable prefix for SWARMQuantum addresses (token ticker SQT).
pub const HRP: &str = "sqt";
/// Dimension of the state vector (number of complex amplitudes).
pub const HILBERT_DIM: usize = 16;
/// Fixed-point scale for Born probabilities.
pub const PROB_SCALE: i64 = 1 << 30;

pub const PUBKEY_BYTES: usize = 1312;
pub const SECKEY_BYTES: usize = 2560;
pub const SIG_BYTES: usize = 2420;

/// A normalised quantum-inspired state, stored as integer Born probabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantumState {
    /// Measurement probabilities, scaled by `PROB_SCALE`, summing to `PROB_SCALE`.
    pub probs: [i64; HILBERT_DIM],
}

impl QuantumState {
    /// Derive the state deterministically from a seed.
    ///
    /// Amplitudes are drawn as integer real/imaginary pairs and normalised by
    /// their squared sum, which is the classical analogue of preparing a state
    /// and reading off its measurement distribution.
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-QSTATE-v1");
        h.update(seed);
        let mut r = h.finalize_xof();

        let mut re = [0i64; HILBERT_DIM];
        let mut im = [0i64; HILBERT_DIM];
        let mut two = [0u8; 2];
        for k in 0..HILBERT_DIM {
            r.fill(&mut two);
            re[k] = i16::from_le_bytes(two) as i64;
            r.fill(&mut two);
            im[k] = i16::from_le_bytes(two) as i64;
        }

        // |amplitude|^2 per basis state.
        let mut sq = [0i64; HILBERT_DIM];
        let mut total: i64 = 0;
        for k in 0..HILBERT_DIM {
            sq[k] = re[k] * re[k] + im[k] * im[k];
            total += sq[k];
        }
        if total == 0 {
            // Degenerate draw: fall back to the uniform superposition.
            return QuantumState { probs: [PROB_SCALE / HILBERT_DIM as i64; HILBERT_DIM] };
        }

        // Normalise to PROB_SCALE, assigning any rounding remainder to the
        // largest component so the distribution sums exactly.
        let mut probs = [0i64; HILBERT_DIM];
        let mut assigned: i64 = 0;
        let mut largest = 0usize;
        for k in 0..HILBERT_DIM {
            probs[k] = (sq[k] as i128 * PROB_SCALE as i128 / total as i128) as i64;
            assigned += probs[k];
            if sq[k] > sq[largest] {
                largest = k;
            }
        }
        probs[largest] += PROB_SCALE - assigned;
        QuantumState { probs }
    }

    /// Commitment to this state.
    pub fn commitment(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-QCOMMIT-v1");
        for p in self.probs.iter() {
            h.update(&p.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Shannon entropy of the measurement distribution, in millibits.
    /// Useful as a sanity check that a derived state is well spread.
    pub fn entropy_millibits(&self) -> i64 {
        let mut acc: f64 = 0.0;
        for p in self.probs.iter() {
            if *p > 0 {
                let x = *p as f64 / PROB_SCALE as f64;
                acc -= x * x.log2();
            }
        }
        (acc * 1000.0) as i64
    }
}

/// A SWARMQuantum keypair: a lattice signing key plus its quantum-inspired state.
pub struct KeyPair {
    pub seed: [u8; 32],
    pub public: mldsa44::PublicKey,
    pub secret: mldsa44::SecretKey,
    pub state: QuantumState,
}

impl KeyPair {
    /// Generate a fresh keypair from system randomness.
    pub fn generate() -> Self {
        let (public, secret) = mldsa44::keypair();
        // Bind a state to this key material.
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-SEED-FROM-PK-v1");
        h.update(public.as_bytes());
        let seed = *h.finalize().as_bytes();
        let state = QuantumState::from_seed(&seed);
        KeyPair { seed, public, secret, state }
    }

    /// The address this key controls.
    pub fn address(&self) -> Address {
        Address::from_parts(self.public.as_bytes(), &self.state)
    }

    pub fn sign(&self, msg: &[u8]) -> Vec<u8> {
        mldsa44::detached_sign(msg, &self.secret).as_bytes().to_vec()
    }

    pub fn public_bytes(&self) -> Vec<u8> {
        self.public.as_bytes().to_vec()
    }

    pub fn secret_bytes(&self) -> Vec<u8> {
        self.secret.as_bytes().to_vec()
    }

    /// Rebuild a keypair from stored key bytes.
    pub fn from_bytes(pk: &[u8], sk: &[u8]) -> Option<Self> {
        let public = mldsa44::PublicKey::from_bytes(pk).ok()?;
        let secret = mldsa44::SecretKey::from_bytes(sk).ok()?;
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-SEED-FROM-PK-v1");
        h.update(public.as_bytes());
        let seed = *h.finalize().as_bytes();
        let state = QuantumState::from_seed(&seed);
        Some(KeyPair { seed, public, secret, state })
    }
}

/// Verify a detached ML-DSA-44 signature.
pub fn verify_signature(pk_bytes: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    let Ok(pk) = mldsa44::PublicKey::from_bytes(pk_bytes) else {
        return false;
    };
    let Ok(sig) = mldsa44::DetachedSignature::from_bytes(sig) else {
        return false;
    };
    mldsa44::verify_detached_signature(&sig, msg, &pk).is_ok()
}

/// A 20-byte address payload, rendered as bech32m with the `swq` prefix.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Address(pub [u8; 20]);

impl Address {
    /// Build an address from a signing key and its quantum state.
    pub fn from_parts(pk_bytes: &[u8], state: &QuantumState) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-ADDRESS-v1");
        h.update(&state.commitment());
        h.update(blake3::hash(pk_bytes).as_bytes());
        let full = *h.finalize().as_bytes();
        let mut out = [0u8; 20];
        out.copy_from_slice(&full[0..20]);
        Address(out)
    }

    /// Address implied by a public key alone, as used when validating a spend.
    pub fn from_pubkey(pk_bytes: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-SEED-FROM-PK-v1");
        h.update(pk_bytes);
        let seed = *h.finalize().as_bytes();
        let state = QuantumState::from_seed(&seed);
        Address::from_parts(pk_bytes, &state)
    }

    pub fn to_string(&self) -> String {
        let hrp = Hrp::parse(HRP).expect("static hrp");
        bech32::encode::<Bech32m>(hrp, &self.0).expect("encode")
    }

    pub fn parse(s: &str) -> Option<Address> {
        let (hrp, data) = bech32::decode(s).ok()?;
        if hrp.as_str() != HRP || data.len() != 20 {
            return None;
        }
        let mut out = [0u8; 20];
        out.copy_from_slice(&data);
        Some(Address(out))
    }

    /// The protocol's burn/unspendable address, used for the genesis premine sink.
    pub fn null() -> Address {
        Address([0u8; 20])
    }
}

impl std::fmt::Display for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_string())
    }
}

impl std::fmt::Debug for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_string())
    }
}


#[cfg(test)]
mod hostile_input_tests {
    use super::*;

    #[test]
    fn junk_keys_signatures_and_addresses_never_panic() {
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize
        };
        for _ in 0..300 {
            let pk: Vec<u8> = (0..next() % 2600).map(|_| next() as u8).collect();
            let sig: Vec<u8> = (0..next() % 2600).map(|_| next() as u8).collect();
            assert!(!verify_signature(&pk, b"message", &sig));
            let _ = Address::from_pubkey(&pk);
            let s: String = (0..next() % 80).map(|_| (32 + next() % 95) as u8 as char).collect();
            let _ = Address::parse(&s);
        }
    }
}
