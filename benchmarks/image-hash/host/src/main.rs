use anyhow::{bail, ensure, Context, Result};
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv, InnerReceipt};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};
use zktee_hashbench_methods::{ZKTEE_STREAM_SHA256_ELF, ZKTEE_STREAM_SHA256_ID};

fn main() -> Result<()> {
    ensure!(
        std::env::var("RISC0_DEV_MODE")
            .unwrap_or_default()
            .is_empty(),
        "dev mode is forbidden"
    );
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 2,
        "usage: zktee-hashbench execute|prove BYTES [NEW_OUTPUT_DIRECTORY]"
    );
    let size: usize = args[1].parse()?;
    ensure!(size <= 64 * 1024 * 1024, "microbenchmark size limit");
    // Synthetic deterministic byte stream. No OCI unpacking or file semantics are claimed.
    let data: Vec<u8> = (0..size)
        .map(|i| (i.wrapping_mul(31).wrapping_add(17) & 255) as u8)
        .collect();
    let start = Instant::now();
    let native_hash = Sha256::digest(&data);
    let native_seconds = start.elapsed().as_secs_f64();
    let mut expected = native_hash.to_vec();
    expected.extend_from_slice(&(size as u64).to_le_bytes());
    let mut builder = ExecutorEnv::builder();
    builder.write_slice(&(size as u64).to_le_bytes());
    builder.write_slice(&data);
    builder.session_limit(Some(512 * 1024 * 1024));
    let env = builder.build()?;
    let start = Instant::now();
    let image_id = risc0_zkvm::sha::Digest::from(ZKTEE_STREAM_SHA256_ID).to_string();
    let result = if args[0] == "execute" {
        let info = default_executor().execute(env, ZKTEE_STREAM_SHA256_ELF)?;
        ensure!(
            info.journal.bytes == expected,
            "guest digest does not match native SHA256"
        );
        let padded: u64 = info.segments.iter().map(|s| 1u64 << s.po2).sum();
        serde_json::json!({"mode": "guest-execution-not-a-proof", "input_bytes": size,
            "native_hash_seconds": native_seconds, "guest_execute_seconds": start.elapsed().as_secs_f64(),
            "sha256": hex::encode(native_hash), "image_id": image_id,
            "user_cycles": info.cycles(), "padded_cycles": padded, "segments": info.segments.len()})
    } else if args[0] == "prove" {
        let output = PathBuf::from(args.get(2).context("prove requires an output directory")?);
        ensure!(!output.exists(), "output must not exist");
        let info = default_prover().prove(env, ZKTEE_STREAM_SHA256_ELF)?;
        let prove_seconds = start.elapsed().as_secs_f64();
        ensure!(
            matches!(info.receipt.inner, InnerReceipt::Composite(_)),
            "not a real composite receipt"
        );
        let verify_start = Instant::now();
        info.receipt.verify(ZKTEE_STREAM_SHA256_ID)?;
        let verify_seconds = verify_start.elapsed().as_secs_f64();
        ensure!(
            info.receipt.journal.bytes == expected,
            "proven digest does not match native SHA256"
        );
        let bytes = bincode::serialize(&info.receipt)?;
        fs::create_dir_all(&output)?;
        fs::write(output.join("receipt.bin"), &bytes)?;
        let metrics = serde_json::json!({"mode": "real-composite-stark-proof", "input_bytes": size,
            "native_hash_seconds": native_seconds, "prove_seconds": prove_seconds, "verify_seconds": verify_seconds,
            "proof_bytes": bytes.len(), "stats": info.stats, "sha256": hex::encode(native_hash),
            "image_id": image_id, "scope": "SHA256 of a synthetic private byte stream; not OCI validity or program legality"});
        fs::write(
            output.join("metrics.json"),
            serde_json::to_vec_pretty(&metrics)?,
        )?;
        metrics
    } else {
        bail!("unknown mode");
    };
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
