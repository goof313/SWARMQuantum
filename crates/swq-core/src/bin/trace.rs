// Writes the problem the kernel simulator should load, and traces the
// reference's own per-step state for the same nonce.
use std::io::Write;
use swq_core::*;

fn main() {
    let seed = [42u8; 32];
    let ham = Hamiltonian::from_seed(&seed);
    let mut f = std::fs::File::create("/tmp/problem.bin").unwrap();
    for row in ham.j.iter() {
        let b: Vec<u8> = row.iter().map(|v| *v as u8).collect();
        f.write_all(&b).unwrap();
    }
    let hb: Vec<u8> = ham.h.iter().map(|v| *v as u8).collect();
    f.write_all(&hb).unwrap();
    f.write_all(&seed).unwrap();
    let nonce: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1002);
    let a = run_attempt(&ham, &seed, nonce);
    println!("FINAL solution {} energy {} traj {}", a.solution, a.energy,
        a.traj_root.iter().map(|b| format!("{:02x}", b)).collect::<String>());
}
