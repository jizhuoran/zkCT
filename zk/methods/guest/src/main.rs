#![no_main]

use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};
use zktee_relation::{evaluate, Witness};

risc0_zkvm::guest::entry!(main);

fn main() {
    let witness: Witness = env::read();
    let (journal, _) = evaluate(&witness, |data| Impl::hash_bytes(data).to_string())
        .expect("private program does not satisfy the static relation");
    env::commit(&journal);
}
