#![no_main]

use risc0_zkvm::{guest::env, sha::rust_crypto::{Digest, Sha256}};
use std::io::Read;

risc0_zkvm::guest::entry!(main);

fn main() {
    let mut input = env::stdin();
    let mut header = [0u8; 8];
    input.read_exact(&mut header).unwrap();
    let length = u64::from_le_bytes(header);
    assert!(length <= 64 * 1024 * 1024, "microbenchmark input bound");
    let mut buffer = vec![0u8; 32 * 1024];
    let mut hasher = Sha256::new();
    let mut remaining = length;
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        input.read_exact(&mut buffer[..count]).unwrap();
        hasher.update(&buffer[..count]);
        remaining -= count as u64;
    }
    let hash = hasher.finalize();
    env::commit_slice(hash.as_slice());
    env::commit_slice(&length.to_le_bytes());
}
