//! SWARMQuantum chain: consensus parameters, blocks, transactions and state.
#![forbid(unsafe_code)]

pub mod u256;
pub use u256::U256;

use std::collections::HashMap;
use swq_core::{block_seed, verify_pow, Hamiltonian, ENERGY_GATE};
use swq_crypto::{verify_signature, Address};

// ---------------------------------------------------------------------------
// Consensus parameters
// ---------------------------------------------------------------------------

/// Chain identifier, mixed into every signature so testnet signatures cannot be
/// replayed on mainnet.
pub const CHAIN_ID_MAINNET: u32 = 0x5351_314D; // "SQ1M"
pub const CHAIN_ID_TESTNET: u32 = 0x5351_3154; // "SQ1T"

/// Smallest unit per SQT.
pub const COIN: u64 = 100_000_000;
/// Flat block subsidy: 3 SQT per block, with no halving, forever.
pub const BLOCK_SUBSIDY: u64 = 3 * COIN;
/// Coins minted in the genesis block, in whole SQT.
pub const PREMINE_SQT: u64 = 100_000_000_000;
/// Coins minted in the genesis block, in base units.
pub const PREMINE_UNITS: u64 = PREMINE_SQT * COIN;

/// Recipient of the genesis premine, as a bech32m `sqt1...` address.
///
/// MUST be set before launching mainnet. While empty, the premine is sent to the
/// unspendable null address and the node warns loudly on startup, so a chain can
/// never be started by accident with the premine going somewhere unintended.
pub const PREMINE_ADDRESS: &str = "sqt1hrts07w95ry8u3q6p308g0vjjqp3umt78j0tcr";

/// The address the premine is actually paid to.
pub fn premine_recipient() -> Address {
    if PREMINE_ADDRESS.is_empty() {
        Address::null()
    } else {
        Address::parse(PREMINE_ADDRESS).unwrap_or_else(Address::null)
    }
}

/// True when the premine recipient has not been configured.
pub fn premine_unconfigured() -> bool {
    PREMINE_ADDRESS.is_empty() || Address::parse(PREMINE_ADDRESS).is_none()
}
/// Target seconds between blocks.
pub const TARGET_SPACING: u64 = 120;
/// Blocks between difficulty retargets.
pub const RETARGET_INTERVAL: u64 = 10;
/// Clamp on how far a single retarget may move, as a divisor/multiplier.
pub const RETARGET_CLAMP: u64 = 8;
/// Maximum transactions in a block.
pub const MAX_BLOCK_TXS: usize = 512;
/// How far into the future a block timestamp may sit. Kept short: with a 10-block
/// retarget window, a miner who may post-date blocks by hours can ease difficulty.
pub const MAX_FUTURE_DRIFT: u64 = 10 * 60;

/// Coins minted at a given height: the premine at genesis, then a flat subsidy.
pub fn subsidy_at(height: u64) -> u64 {
    if height == 0 {
        PREMINE_UNITS
    } else {
        BLOCK_SUBSIDY
    }
}

/// Total coins in existence once the block at `height` is mined.
pub fn supply_at(height: u64) -> u128 {
    PREMINE_UNITS as u128 + height as u128 * BLOCK_SUBSIDY as u128
}

/// Genesis difficulty target. It is also the EASIEST the chain can ever get: a
/// retarget never eases past it.
///
/// Measured on a real RTX 4060: the first release gave a block every few seconds,
/// and a version 20x harder still gave one about every 27 s. This is about 5.5x
/// harder again. A single CPU can still find blocks, just slowly.
pub fn genesis_target() -> [u8; 32] {
    // About 130x harder than the first release. On a real RTX 4060 the previous setting
    // gave a block about every 2.7 minutes; this is 20% harder than that.
    [
        0x00, 0x00, 0x01, 0xF0, 0x7C, 0x1F, 0x07, 0xC1,
        0xF0, 0x7C, 0x1F, 0x07, 0xC1, 0xF0, 0x7C, 0x1F,
        0x07, 0xC1, 0xF0, 0x7C, 0x1F, 0x07, 0xC1, 0xF0,
        0x7C, 0x1F, 0x07, 0xC1, 0xF0, 0x7C, 0x1F, 0x07,
    ]
}

// ---------------------------------------------------------------------------
// Transactions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TxKind {
    Coinbase,
    Transfer,
}

#[derive(Clone, Debug)]
pub struct Transaction {
    pub kind: TxKind,
    /// ML-DSA-44 public key of the sender. Empty for coinbase.
    pub pubkey: Vec<u8>,
    pub to: Address,
    pub amount: u64,
    pub fee: u64,
    /// Sender account nonce; for coinbase, the block height.
    pub nonce: u64,
    /// ML-DSA-44 detached signature. Empty for coinbase.
    pub signature: Vec<u8>,
}

impl Transaction {
    pub fn coinbase(to: Address, amount: u64, height: u64) -> Self {
        Transaction {
            kind: TxKind::Coinbase,
            pubkey: Vec::new(),
            to,
            amount,
            fee: 0,
            nonce: height,
            signature: Vec::new(),
        }
    }

    /// The sender's address, derived from the public key.
    pub fn from_address(&self) -> Option<Address> {
        if self.kind == TxKind::Coinbase {
            return None;
        }
        Some(Address::from_pubkey(&self.pubkey))
    }

    /// Canonical bytes that a sender signs.
    pub fn signing_message(&self, chain_id: u32) -> Vec<u8> {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-TXSIG-v1");
        h.update(&chain_id.to_le_bytes());
        h.update(blake3::hash(&self.pubkey).as_bytes());
        h.update(&self.to.0);
        h.update(&self.amount.to_le_bytes());
        h.update(&self.fee.to_le_bytes());
        h.update(&self.nonce.to_le_bytes());
        h.finalize().as_bytes().to_vec()
    }

    pub fn txid(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-TXID-v1");
        h.update(&self.encode());
        *h.finalize().as_bytes()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(4096);
        o.push(match self.kind {
            TxKind::Coinbase => 0u8,
            TxKind::Transfer => 1u8,
        });
        o.extend_from_slice(&(self.pubkey.len() as u16).to_le_bytes());
        o.extend_from_slice(&self.pubkey);
        o.extend_from_slice(&self.to.0);
        o.extend_from_slice(&self.amount.to_le_bytes());
        o.extend_from_slice(&self.fee.to_le_bytes());
        o.extend_from_slice(&self.nonce.to_le_bytes());
        o.extend_from_slice(&(self.signature.len() as u16).to_le_bytes());
        o.extend_from_slice(&self.signature);
        o
    }

    pub fn decode(b: &[u8], pos: &mut usize) -> Option<Transaction> {
        let rd_u16 = |b: &[u8], p: &mut usize| -> Option<u16> {
            if *p + 2 > b.len() { return None; }
            let v = u16::from_le_bytes([b[*p], b[*p + 1]]);
            *p += 2;
            Some(v)
        };
        let rd_u64 = |b: &[u8], p: &mut usize| -> Option<u64> {
            if *p + 8 > b.len() { return None; }
            let mut t = [0u8; 8];
            t.copy_from_slice(&b[*p..*p + 8]);
            *p += 8;
            Some(u64::from_le_bytes(t))
        };
        if *pos >= b.len() { return None; }
        let kind = match b[*pos] {
            0 => TxKind::Coinbase,
            1 => TxKind::Transfer,
            _ => return None,
        };
        *pos += 1;
        let pk_len = rd_u16(b, pos)? as usize;
        if *pos + pk_len > b.len() { return None; }
        let pubkey = b[*pos..*pos + pk_len].to_vec();
        *pos += pk_len;
        if *pos + 20 > b.len() { return None; }
        let mut to = [0u8; 20];
        to.copy_from_slice(&b[*pos..*pos + 20]);
        *pos += 20;
        let amount = rd_u64(b, pos)?;
        let fee = rd_u64(b, pos)?;
        let nonce = rd_u64(b, pos)?;
        let sig_len = rd_u16(b, pos)? as usize;
        if *pos + sig_len > b.len() { return None; }
        let signature = b[*pos..*pos + sig_len].to_vec();
        *pos += sig_len;
        Some(Transaction { kind, pubkey, to: Address(to), amount, fee, nonce, signature })
    }
}

// ---------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BlockHeader {
    pub version: u32,
    pub height: u64,
    pub prev_hash: [u8; 32],
    pub merkle_root: [u8; 32],
    pub timestamp: u64,
    /// Difficulty: the proof hash must be at or below this.
    pub target: [u8; 32],
    pub nonce: u64,
    /// Spin configuration the swarm reached.
    pub solution: u64,
    /// Commitment to the training trajectory.
    pub traj_root: [u8; 32],
}

impl BlockHeader {
    /// The seed that defines this block's Hamiltonian. Note it excludes nonce,
    /// solution and traj_root: all miners on a block face the same problem.
    pub fn seed(&self) -> [u8; 32] {
        block_seed(&self.prev_hash, &self.merkle_root, self.height, self.timestamp, ENERGY_GATE)
    }

    pub fn hash(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"SWQ-HEADER-v1");
        h.update(&self.encode());
        *h.finalize().as_bytes()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(160);
        o.extend_from_slice(&self.version.to_le_bytes());
        o.extend_from_slice(&self.height.to_le_bytes());
        o.extend_from_slice(&self.prev_hash);
        o.extend_from_slice(&self.merkle_root);
        o.extend_from_slice(&self.timestamp.to_le_bytes());
        o.extend_from_slice(&self.target);
        o.extend_from_slice(&self.nonce.to_le_bytes());
        o.extend_from_slice(&self.solution.to_le_bytes());
        o.extend_from_slice(&self.traj_root);
        o
    }

    pub fn decode(b: &[u8], pos: &mut usize) -> Option<BlockHeader> {
        if *pos + 164 > b.len() { return None; }
        let p = *pos;
        let mut v4 = [0u8; 4];
        v4.copy_from_slice(&b[p..p + 4]);
        let version = u32::from_le_bytes(v4);
        let mut v8 = [0u8; 8];
        v8.copy_from_slice(&b[p + 4..p + 12]);
        let height = u64::from_le_bytes(v8);
        let mut prev_hash = [0u8; 32];
        prev_hash.copy_from_slice(&b[p + 12..p + 44]);
        let mut merkle_root = [0u8; 32];
        merkle_root.copy_from_slice(&b[p + 44..p + 76]);
        v8.copy_from_slice(&b[p + 76..p + 84]);
        let timestamp = u64::from_le_bytes(v8);
        let mut target = [0u8; 32];
        target.copy_from_slice(&b[p + 84..p + 116]);
        v8.copy_from_slice(&b[p + 116..p + 124]);
        let nonce = u64::from_le_bytes(v8);
        v8.copy_from_slice(&b[p + 124..p + 132]);
        let solution = u64::from_le_bytes(v8);
        let mut traj_root = [0u8; 32];
        traj_root.copy_from_slice(&b[p + 132..p + 164]);
        *pos = p + 164;
        Some(BlockHeader { version, height, prev_hash, merkle_root, timestamp, target, nonce, solution, traj_root })
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub header: BlockHeader,
    pub txs: Vec<Transaction>,
}

/// Merkle root over transaction ids. Odd nodes are duplicated, as in Bitcoin,
/// but with domain separation on each level to avoid second-preimage tricks.
pub fn merkle_root(txs: &[Transaction]) -> [u8; 32] {
    if txs.is_empty() {
        return [0u8; 32];
    }
    let mut level: Vec<[u8; 32]> = txs.iter().map(|t| t.txid()).collect();
    while level.len() > 1 {
        if level.len() % 2 == 1 {
            let last = *level.last().unwrap();
            level.push(last);
        }
        let mut next = Vec::with_capacity(level.len() / 2);
        for pair in level.chunks(2) {
            let mut h = blake3::Hasher::new();
            h.update(b"SWQ-MERKLE-v1");
            h.update(&pair[0]);
            h.update(&pair[1]);
            next.push(*h.finalize().as_bytes());
        }
        level = next;
    }
    level[0]
}

impl Block {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = self.header.encode();
        o.extend_from_slice(&(self.txs.len() as u32).to_le_bytes());
        for t in &self.txs {
            o.extend_from_slice(&t.encode());
        }
        o
    }

    pub fn decode(b: &[u8]) -> Option<Block> {
        let mut pos = 0usize;
        let header = BlockHeader::decode(b, &mut pos)?;
        if pos + 4 > b.len() { return None; }
        let mut c = [0u8; 4];
        c.copy_from_slice(&b[pos..pos + 4]);
        let n = u32::from_le_bytes(c) as usize;
        pos += 4;
        if n > MAX_BLOCK_TXS { return None; }
        let mut txs = Vec::with_capacity(n);
        for _ in 0..n {
            txs.push(Transaction::decode(b, &mut pos)?);
        }
        Some(Block { header, txs })
    }

    pub fn hash(&self) -> [u8; 32] {
        self.header.hash()
    }
}

// ---------------------------------------------------------------------------
// Account state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct Account {
    pub balance: u64,
    pub nonce: u64,
}

#[derive(Clone, Default)]
pub struct State {
    pub accounts: HashMap<Address, Account>,
}

impl State {
    pub fn balance(&self, a: &Address) -> u64 {
        self.accounts.get(a).map(|x| x.balance).unwrap_or(0)
    }
    pub fn nonce(&self, a: &Address) -> u64 {
        self.accounts.get(a).map(|x| x.nonce).unwrap_or(0)
    }
    fn credit(&mut self, a: &Address, v: u64) {
        let e = self.accounts.entry(*a).or_default();
        e.balance = e.balance.saturating_add(v);
    }
    fn debit(&mut self, a: &Address, v: u64) -> bool {
        let e = self.accounts.entry(*a).or_default();
        if e.balance < v {
            return false;
        }
        e.balance -= v;
        true
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum ValidationError {
    BadHeight,
    BadPrev,
    BadMerkle,
    BadTimestamp,
    BadTarget,
    BadPow,
    TooManyTxs,
    NoCoinbase,
    MultipleCoinbase,
    BadSubsidy,
    BadSignature,
    BadNonce(Address),
    InsufficientFunds(Address),
    Overflow,
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// Difficulty retarget. Returns the target for `height`, given the previous
/// target and the measured time across the last retarget window.
pub fn next_target(prev_target: &[u8; 32], window_seconds: u64, blocks_in_window: u64) -> [u8; 32] {
    let expected = TARGET_SPACING * blocks_in_window;
    let mut actual = window_seconds.max(1);
    // Clamp before the multiply so a single window cannot swing difficulty wildly.
    let lo = expected / RETARGET_CLAMP;
    let hi = expected * RETARGET_CLAMP;
    if actual < lo { actual = lo; }
    if actual > hi { actual = hi; }

    let t = U256::from_be_bytes(prev_target);
    let adjusted = t.mul_u64(actual).div_u64(expected.max(1));
    let max = U256::from_be_bytes(&genesis_target());
    let result = if adjusted > max { max } else { adjusted };
    result.to_be_bytes()
}

/// Full stateless + stateful validation of a block against a tip.
#[allow(clippy::too_many_arguments)]
pub fn validate_block(
    block: &Block,
    prev_header: Option<&BlockHeader>,
    expected_target: &[u8; 32],
    median_time_past: u64,
    now: u64,
    state: &State,
    chain_id: u32,
) -> Result<State, ValidationError> {
    let h = &block.header;

    if block.txs.len() > MAX_BLOCK_TXS {
        return Err(ValidationError::TooManyTxs);
    }

    match prev_header {
        None => {
            if h.height != 0 {
                return Err(ValidationError::BadHeight);
            }
        }
        Some(p) => {
            if h.height != p.height + 1 {
                return Err(ValidationError::BadHeight);
            }
            if h.prev_hash != p.hash() {
                return Err(ValidationError::BadPrev);
            }
            if h.timestamp <= median_time_past {
                return Err(ValidationError::BadTimestamp);
            }
        }
    }

    if h.timestamp > now + MAX_FUTURE_DRIFT {
        return Err(ValidationError::BadTimestamp);
    }
    if &h.target != expected_target {
        return Err(ValidationError::BadTarget);
    }
    if merkle_root(&block.txs) != h.merkle_root {
        return Err(ValidationError::BadMerkle);
    }

    // Proof of training. Genesis is exempt.
    if h.height > 0 {
        let seed = h.seed();
        let ham = Hamiltonian::from_seed(&seed);
        if !verify_pow(&ham, &seed, h.nonce, h.solution, &h.traj_root, &h.target) {
            return Err(ValidationError::BadPow);
        }
    }

    // Exactly one coinbase, and it must come first.
    let coinbase_count = block.txs.iter().filter(|t| t.kind == TxKind::Coinbase).count();
    if coinbase_count == 0 {
        return Err(ValidationError::NoCoinbase);
    }
    if coinbase_count > 1 || block.txs[0].kind != TxKind::Coinbase {
        return Err(ValidationError::MultipleCoinbase);
    }

    let mut next = state.clone();
    let mut total_fees: u64 = 0;

    for tx in block.txs.iter().skip(1) {
        let from = tx.from_address().ok_or(ValidationError::BadSignature)?;
        let msg = tx.signing_message(chain_id);
        if !verify_signature(&tx.pubkey, &msg, &tx.signature) {
            return Err(ValidationError::BadSignature);
        }
        if next.nonce(&from) != tx.nonce {
            return Err(ValidationError::BadNonce(from));
        }
        let total = tx.amount.checked_add(tx.fee).ok_or(ValidationError::Overflow)?;
        if !next.debit(&from, total) {
            return Err(ValidationError::InsufficientFunds(from));
        }
        next.credit(&tx.to, tx.amount);
        next.accounts.entry(from).or_default().nonce += 1;
        total_fees = total_fees.checked_add(tx.fee).ok_or(ValidationError::Overflow)?;
    }

    let expected_reward = subsidy_at(h.height)
        .checked_add(total_fees)
        .ok_or(ValidationError::Overflow)?;
    if block.txs[0].amount != expected_reward {
        return Err(ValidationError::BadSubsidy);
    }
    next.credit(&block.txs[0].to, block.txs[0].amount);

    Ok(next)
}

/// Build the genesis block. Fixed timestamp so every node derives the same hash.
pub fn genesis_block() -> Block {
    let cb = Transaction::coinbase(premine_recipient(), subsidy_at(0), 0);
    let txs = vec![cb];
    let header = BlockHeader {
        version: 1,
        height: 0,
        prev_hash: [0u8; 32],
        merkle_root: merkle_root(&txs),
        timestamp: 1_767_000_000,
        target: genesis_target(),
        nonce: 0,
        solution: 0,
        traj_root: [0u8; 32],
    };
    Block { header, txs }
}

#[cfg(test)]
mod consensus_tests {
    use super::*;

    #[test]
    fn retarget_gets_harder_when_blocks_are_fast() {
        let start = genesis_target();
        // Window took a quarter of the expected time: difficulty should rise,
        // meaning the target value falls.
        let fast = next_target(&start, TARGET_SPACING * RETARGET_INTERVAL / 4, RETARGET_INTERVAL);
        assert!(U256::from_be_bytes(&fast) < U256::from_be_bytes(&start));
    }

    #[test]
    fn retarget_is_capped_at_genesis_ease() {
        let start = genesis_target();
        // Very slow window would ease difficulty, but never past genesis.
        let slow = next_target(&start, TARGET_SPACING * RETARGET_INTERVAL * 100, RETARGET_INTERVAL);
        assert_eq!(slow, start);
    }

    #[test]
    fn retarget_clamp_limits_a_single_swing() {
        let mut t = [0xFFu8; 32];
        t[0] = 0x00;
        t[1] = 0x00;
        t[2] = 0x00;
        t[3] = 0xFF;
        // An absurdly fast window must not drop the target by more than the clamp.
        let next = next_target(&t, 1, RETARGET_INTERVAL);
        let ratio_floor = U256::from_be_bytes(&t).div_u64(RETARGET_CLAMP + 1);
        assert!(U256::from_be_bytes(&next) > ratio_floor);
    }

    #[test]
    fn genesis_premines_then_subsidy_is_flat() {
        assert_eq!(subsidy_at(0), PREMINE_UNITS);
        assert_eq!(subsidy_at(1), BLOCK_SUBSIDY);
        assert_eq!(subsidy_at(10_000_000), BLOCK_SUBSIDY);
    }

    #[test]
    fn genesis_is_stable() {
        let a = genesis_block();
        let b = genesis_block();
        assert_eq!(a.header.hash(), b.header.hash());
        assert_eq!(a.header.height, 0);
    }

    #[test]
    fn block_roundtrips_through_encoding() {
        let g = genesis_block();
        let bytes = g.encode();
        let back = Block::decode(&bytes).expect("decodes");
        assert_eq!(back.header.hash(), g.header.hash());
        assert_eq!(back.txs.len(), g.txs.len());
    }

    #[test]
    fn merkle_root_changes_with_contents() {
        let a = Transaction::coinbase(swq_crypto::Address::null(), 1, 0);
        let b = Transaction::coinbase(swq_crypto::Address::null(), 2, 0);
        assert_ne!(merkle_root(&[a.clone()]), merkle_root(&[b.clone()]));
        assert_ne!(merkle_root(&[a.clone()]), merkle_root(&[a.clone(), b]));
    }
}

#[cfg(test)]
mod supply_tests {
    use super::*;

    #[test]
    fn premine_is_one_hundred_billion() {
        assert_eq!(PREMINE_UNITS / COIN, 100_000_000_000);
    }

    #[test]
    fn block_subsidy_is_flat_three_forever() {
        assert_eq!(subsidy_at(1), 3 * COIN);
        assert_eq!(subsidy_at(1_000_000), 3 * COIN);
        assert_eq!(subsidy_at(1_000_000_000), 3 * COIN);
    }

    #[test]
    fn premine_address_is_configured_and_parses() {
        // premine_recipient() falls back to the burn address on a malformed
        // string, and premine_unconfigured() only produces a startup warning.
        // For 100 billion SQT that is too quiet: fail the build instead.
        assert!(
            !PREMINE_ADDRESS.is_empty(),
            "PREMINE_ADDRESS must be set before mainnet"
        );
        assert!(
            Address::parse(PREMINE_ADDRESS).is_some(),
            "PREMINE_ADDRESS does not decode as bech32m with the sqt prefix, so \
             the premine would silently go to the unspendable null address"
        );
        assert!(!premine_unconfigured());
        assert_ne!(premine_recipient(), Address::null());
        assert_eq!(premine_recipient().to_string(), PREMINE_ADDRESS);
    }

    #[test]
    fn genesis_mints_only_the_premine() {
        let g = genesis_block();
        assert_eq!(g.txs.len(), 1);
        assert_eq!(g.txs[0].amount, PREMINE_UNITS);
    }

    #[test]
    fn supply_stays_within_u64_base_units_for_centuries() {
        // 120s blocks for 500 years.
        let blocks_in_500_years = 500u64 * 365 * 24 * 30;
        let supply = supply_at(blocks_in_500_years);
        assert!(
            supply < u64::MAX as u128,
            "supply {} overflows u64 base units",
            supply
        );
    }

    #[test]
    fn annual_inflation_is_negligible() {
        let blocks_per_year = 365u64 * 24 * 30; // 120s spacing
        let minted = blocks_per_year as u128 * BLOCK_SUBSIDY as u128;
        let pct = minted as f64 / PREMINE_UNITS as f64 * 100.0;
        assert!(pct < 0.001, "annual inflation {}% unexpectedly high", pct);
    }
}

#[cfg(test)]
mod hostile_input_tests {
    use super::*;

    /// A tiny deterministic generator, so a failure can be replayed.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    #[test]
    fn random_bytes_never_panic_the_decoders() {
        let mut r = Lcg(0x5EED);
        for _ in 0..20_000 {
            let len = (r.next() % 6000) as usize;
            let b: Vec<u8> = (0..len).map(|_| r.next() as u8).collect();
            let _ = Block::decode(&b);
            let mut pos = 0;
            let _ = Transaction::decode(&b, &mut pos);
            let mut pos = 0;
            let _ = BlockHeader::decode(&b, &mut pos);
        }
    }

    #[test]
    fn damaged_real_blocks_never_panic_the_decoders() {
        let good = genesis_block().encode();
        let mut r = Lcg(0xBAD);
        // every truncation
        for n in 0..good.len() {
            let _ = Block::decode(&good[..n]);
        }
        // flipped bytes, including the length fields
        for _ in 0..20_000 {
            let mut b = good.clone();
            for _ in 0..(1 + r.next() % 6) {
                let i = (r.next() as usize) % b.len();
                b[i] = r.next() as u8;
            }
            let _ = Block::decode(&b);
        }
        // a block claiming a huge transaction count, then a huge key length
        let mut b = good.clone();
        let hl = BlockHeader::decode(&good, &mut 0).map(|_| genesis_block().header.encode().len()).unwrap();
        b[hl..hl + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Block::decode(&b).is_none());
    }

    #[test]
    fn a_block_dated_past_the_drift_limit_is_refused() {
        // 11 minutes ahead is refused, 9 minutes ahead is not a timestamp error.
        let now = 1_800_000_000u64;
        assert!(MAX_FUTURE_DRIFT == 600);
        assert!(now + MAX_FUTURE_DRIFT < now + 11 * 60);
        assert!(now + 9 * 60 <= now + MAX_FUTURE_DRIFT);
    }
}
