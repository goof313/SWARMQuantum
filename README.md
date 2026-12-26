# SWARMQuantum

The protocol core for **SWARMQuantum** — a chain whose proof of work is training
a swarm of neural networks, not hashing.

Token **SQT**. Post-quantum signatures from day one.

This repository holds the consensus library that every other piece depends on,
so that the node and the miner can never disagree about what a valid block is:

| Crate | What it is |
|---|---|
| `swq-core` | The proof of work: the Ising Hamiltonian, the fixed-point swarm trainer, and the verifier. |
| `swq-crypto` | ML-DSA-44 keys, signatures, and `sqt1…` addresses. |
| `swq-chain` | Blocks, transactions, state, difficulty retargeting, consensus parameters. |

## The idea

Every block defines its own quantum-inspired Ising lattice. Mining means
training seven tiny networks ("nanos") to drive that lattice's energy down. A
block is valid only if the run reached a genuinely low energy, won the hash
lottery, and replays exactly from its nonce.

Read [docs/PROTOCOL.md](docs/PROTOCOL.md) for the full specification.

Two design points worth stating plainly, because they are where the obvious
version of this idea goes wrong:

**The winning condition is energy, not weight norm.** If you make "small
weights" the target, a miner submits near-zero weights and wins without training
anything. Energy cannot be faked that way: degenerate weights score near −150
against a gate of −18 000.

**Difficulty rides on a hash, not on energy.** A lattice has a true ground
state, so an energy-only target has a hardest possible setting past which no
nonce can ever win and the chain halts forever. The energy gate is a fixed
quality floor; the unbounded hash target carries difficulty.

## Using it

```toml
[dependencies]
swq-core = { git = "https://github.com/goof313/SWARMQuantum" }
swq-chain = { git = "https://github.com/goof313/SWARMQuantum" }
swq-crypto = { git = "https://github.com/goof313/SWARMQuantum" }
```

```bash
cargo test --release    # consensus, supply and difficulty tests
```

## The rest of the project

- [SWARMNode](https://github.com/goof313/SWARMNode) — full node, mining pool, wallet CLI
- [SWARMQminer](https://github.com/goof313/SWARMQminer) — CPU and CUDA miner
- [SWARMQwallet](https://github.com/goof313/SWARMQwallet) — web wallet

MIT licensed.
