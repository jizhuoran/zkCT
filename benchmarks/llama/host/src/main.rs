use anyhow::{bail, ensure, Result};
use bincode::Options;
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv, InnerReceipt, Receipt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{env, fs, io::Write, time::Instant};
use zktee_llama_methods::{
    ZKTEE_COMPARISON_ELF, ZKTEE_COMPARISON_ID, ZKTEE_LING_ELF, ZKTEE_LING_ID,
    ZKTEE_LLAMA_OPTIMIZED_ELF, ZKTEE_LLAMA_OPTIMIZED_ID, ZKTEE_LLAMA_PREFILL_ELF,
    ZKTEE_LLAMA_PREFILL_ID, ZKTEE_LLAMA_WIDE_ELF, ZKTEE_LLAMA_WIDE_ID, ZKTEE_SHORT_INPUTS_ELF,
    ZKTEE_SHORT_INPUTS_ID,
};

fn journal(raw: &[u8], root: &[u8], policy: &[u64; 3], comparison: bool) -> Result<Value> {
    ensure!(
        raw.len() == 120 && &raw[..32] == root,
        "wrong statement or commitment"
    );
    let fields: Vec<u64> = raw[32..]
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    ensure!(&fields[..3] == policy, "wrong input length or policy");
    if comparison {
        return Ok(json!({
            "commitment": hex::encode(root), "tokens": fields[0],
            "min_logical_macs": fields[1], "max_live_elements": fields[2],
            "logical_macs": fields[3], "matmul_macs": fields[4], "attention_macs": fields[5],
            "peak_live_elements": fields[6], "demo_padded_macs": fields[7],
            "prompt_tokens": fields[8], "profile": fields[9], "quantization_bits": fields[10],
        }));
    }
    Ok(json!({
        "commitment": hex::encode(root), "tokens": fields[0],
        "min_logical_macs": fields[1], "max_tensor_arena_bytes": fields[2],
        "logical_macs": fields[3], "matmul_macs": fields[4], "dense_attention_macs": fields[5],
        "parameters": fields[6], "referenced_weight_bytes": fields[7], "kv_payload_bytes": fields[8],
        "peak_live_tensor_bytes": fields[9], "tensor_arena_bytes": fields[10],
    }))
}

fn main() -> Result<()> {
    ensure!(
        env::var("RISC0_DEV_MODE").unwrap_or_default().is_empty(),
        "dev mode forbidden"
    );
    let args: Vec<_> = env::args().skip(1).collect();
    // The verifier selects one pinned guest, never an ID supplied by the receipt.
    let short = args.first().is_some_and(|s| s == "--short-inputs");
    let comparison = short || args.first().is_some_and(|s| s == "--comparison");
    let ling = args.first().is_some_and(|s| s == "--ling");
    let domain: &[u8] = if ling {
        b"zktee/ling-moe-ir/v1\0"
    } else if comparison {
        b"zktee/comparison-ir/v1\0"
    } else {
        b"zktee/llama-bf16-ir/v1\0"
    };
    let (a, elf, image_id) = if ling {
        (&args[1..], ZKTEE_LING_ELF, ZKTEE_LING_ID)
    } else if short {
        (&args[1..], ZKTEE_SHORT_INPUTS_ELF, ZKTEE_SHORT_INPUTS_ID)
    } else if comparison {
        (&args[1..], ZKTEE_COMPARISON_ELF, ZKTEE_COMPARISON_ID)
    } else if args.first().is_some_and(|s| s == "--baseline") {
        (&args[1..], ZKTEE_LLAMA_PREFILL_ELF, ZKTEE_LLAMA_PREFILL_ID)
    } else if args.first().is_some_and(|s| s == "--wide") {
        (&args[1..], ZKTEE_LLAMA_WIDE_ELF, ZKTEE_LLAMA_WIDE_ID)
    } else {
        (
            &args[..],
            ZKTEE_LLAMA_OPTIMIZED_ELF,
            ZKTEE_LLAMA_OPTIMIZED_ID,
        )
    };
    let id = risc0_zkvm::sha::Digest::from(image_id).to_string();
    if a == ["identity"] {
        println!(
            "{}",
            json!({"image_id": id, "relation": std::str::from_utf8(&domain[..domain.len()-1])?})
        );
        return Ok(());
    }
    ensure!(a.len() == 6, "execute|prove PROGRAM T MIN_MAC MAX_ARENA RECEIPT or verify RECEIPT T MIN_MAC MAX_ARENA ROOT");
    let policy = [a[2].parse::<u64>()?, a[3].parse()?, a[4].parse()?];
    let result = if a[0] == "verify" {
        let root = hex::decode(&a[5])?;
        ensure!(
            root.len() == 32 && fs::metadata(&a[1])?.len() <= 16 << 20,
            "bad size"
        );
        let raw = fs::read(&a[1])?;
        let receipt: Receipt = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .reject_trailing_bytes()
            .with_limit(16 << 20)
            .deserialize(&raw)?;
        ensure!(
            matches!(receipt.inner, InnerReceipt::Composite(_)),
            "wrong receipt type"
        );
        let start = Instant::now();
        receipt.verify(image_id)?;
        let claim = journal(&receipt.journal.bytes, &root, &policy, comparison)?;
        json!({"mode":"verified", "image_id":id, "journal":claim,
               "verify_seconds":start.elapsed().as_secs_f64(), "proof_bytes":raw.len()})
    } else {
        ensure!(fs::metadata(&a[1])?.len() <= 65536, "program too large");
        let raw = fs::read(&a[1])?;
        let root = Sha256::new()
            .chain_update(domain)
            .chain_update(&raw)
            .finalize();
        let mut builder = ExecutorEnv::builder();
        builder
            .write_slice(&policy)
            .write_slice(&[raw.len() as u32])
            .write_slice(&raw);
        builder.session_limit(Some(4 << 20));
        let env = builder.build()?;
        let start = Instant::now();
        match a[0].as_str() {
            "execute" => {
                let info = default_executor().execute(env, elf)?;
                let seconds = start.elapsed().as_secs_f64();
                let padded: u64 = info.segments.iter().map(|s| 1u64 << s.po2).sum();
                json!({"mode":"execution-only", "image_id":id, "execute_seconds":seconds,
                       "journal":journal(&info.journal.bytes, &root, &policy, comparison)?,
                       "user_cycles":info.cycles(), "total_cycles":padded, "segments":info.segments.len()})
            }
            "prove" => {
                let info = default_prover().prove(env, elf)?;
                let seconds = start.elapsed().as_secs_f64();
                ensure!(
                    matches!(info.receipt.inner, InnerReceipt::Composite(_)),
                    "wrong receipt type"
                );
                let claim = journal(&info.receipt.journal.bytes, &root, &policy, comparison)?;
                let bytes = bincode::serialize(&info.receipt)?;
                fs::File::create_new(&a[5])?.write_all(&bytes)?;
                json!({"mode":"composite-stark", "image_id":id, "prove_seconds":seconds,
                       "journal":claim, "stats":info.stats, "proof_bytes":bytes.len()})
            }
            _ => bail!("unknown command"),
        }
    };
    println!("{result}");
    Ok(())
}
