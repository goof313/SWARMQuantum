# SWARMQuantum protocol

Token **SQT**. Addresses `sqt1…` (bech32m). Signatures ML-DSA-44 (FIPS 204).

## Proof of work: Swarm Proof-of-Training

Each block carries a quantum-inspired Ising Hamiltonian derived from its own
header:

```
H(s) = -sum_{i<j} J_ij s_i s_j - sum_i h_i s_i      s in {-1,+1}^64
```

`J` and `h` come from `BLAKE3("SWQ-HAMILTONIAN-v1" || block_seed)`, so every
miner on a given block attacks the same problem and any verifier can rebuild it.

One attempt is one full training run:

1. `attempt_seed = mix(block_seed, nonce)` seeds a splitmix64 stream.
2. Seven "nano" networks are initialised from that stream. Each is
   `latent(8) -> hidden(32) -> spins(64)`, int16 weights, Q15 fixed point.
3. For 24 steps every nano runs forward, its spins are hardened to a
   configuration, and its mean-field energy gradient is backpropagated with
   integer SGD. The swarm's best configuration so far is fed back into every
   nano's latent input, which is what couples the swarm.
4. Every 6 steps the weakest nano is restarted from the strongest, perturbed.
5. The run commits to a rolling integer digest of its whole trajectory.

A block is valid when all three hold:

| Rule | Purpose |
|---|---|
| `H(solution) <= ENERGY_GATE` (−18 000) | The run was a real optimisation. Degenerate or random weights score near −150 and fail by two orders of magnitude. |
| `BLAKE3(traj_root ‖ solution ‖ nonce) < target` | The difficulty lottery. Unbounded, so the chain never stalls. |
| Replaying `nonce` reproduces `solution` and `traj_root` exactly | The training actually ran. |

### Why the work is split in two

A pure energy target cannot carry difficulty. The Hamiltonian has a true ground
state, so there is a hardest possible target past which no nonce can ever win
and the chain stops permanently. The energy gate is therefore a fixed quality
floor that honest attempts clear 100% of the time, and the hash target is the
difficulty knob.

Measured over 12 blocks x 400 attempts: median attempt reaches about −24 000,
the worst anywhere was −19 122, and random configurations average −150. The
gate at −18 000 has never rejected an honest attempt.

### Determinism

Every operation is integer fixed-point: a baked 513-entry tanh table with linear
interpolation, arithmetic right shifts, saturating int16 weights. No floating
point anywhere in consensus, so a run is bit-identical on any CPU or GPU. The
CUDA kernel's primitives are cross-checked against the Rust reference, and the
miner refuses to mine on a device whose output does not match.

### Verification cost

One attempt. A verifier replays the training once (about 1 ms) after two cheap
rejections: the energy check is 4 096 integer ops, the hash check is one BLAKE3
compression.

## Chain parameters

| | |
|---|---|
| Token | SQT, 8 decimals |
| Genesis premine | 100 000 000 000 SQT |
| Block subsidy | 3 SQT, flat, no halving |
| Target spacing | 120 s |
| Retarget | every 60 blocks, clamped to 4x per window |
| Signatures | ML-DSA-44: 1 312 B public key, 2 420 B signature |
| Transaction size | about 3 781 B |
| Model | accounts with nonces, not UTXOs |

Annual emission is 788 400 SQT against a 100 billion base, so inflation is
0.0008% a year.

## Addresses

A key is an ML-DSA-44 pair. The seed also defines a normalised state vector in a
16-dimensional Hilbert space; the address commits to that state's Born-rule
measurement probabilities alongside the signing key:

```
address = bech32m("sqt", BLAKE3("SWQ-ADDRESS-v1" || qstate_commitment || BLAKE3(pubkey))[0..20])
```

The lattice signature is what secures spending. The state is the quantum-inspired
derivation from the original design, carried through in a form that is actually
reconstructible and verifiable.
