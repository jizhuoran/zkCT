use anyhow::{bail, ensure, Context, Result};
use bincode::Options;
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv, InnerReceipt, Receipt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, time::Instant};
use zktee_methods::{ZKTEE_STATIC_ANALYZER_ELF, ZKTEE_STATIC_ANALYZER_ID};
use zktee_relation::{evaluate, Journal, Witness};

const BACKEND: &str = "risc0-3.1.0-composite-stark";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    preimage: String,
    policy_json: String,
    reveal_cost: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProofDocument {
    schema: String,
    backend: String,
    image_id: String,
    journal: Journal,
    proof_bytes: usize,
}

fn image_id() -> String {
    risc0_zkvm::sha::Digest::from(ZKTEE_STATIC_ANALYZER_ID).to_string()
}

fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>> {
    ensure!(fs::metadata(path)?.len() <= max, "file size limit exceeded");
    Ok(fs::read(path)?)
}

fn read_witness(path: &Path) -> Result<Witness> {
    let input: Input = serde_json::from_slice(&read_bounded(path, 16 * 1024 * 1024)?)?;
    Ok(Witness {
        preimage: input.preimage.into_bytes(),
        policy_json: input.policy_json.into_bytes(),
        reveal_cost: input.reveal_cost,
    })
}

fn print_json(value: impl Serialize) -> Result<()> {
    println!("{}", serde_json::to_string(&value)?);
    Ok(())
}

fn main() -> Result<()> {
    // Both verifier compilation and this runtime guard prevent accepting fake receipts.
    ensure!(
        !std::env::var("RISC0_DEV_MODE").is_ok_and(|v| !["", "0", "false"].contains(&v.as_str())),
        "RISC0_DEV_MODE is forbidden"
    );
    let mut args = std::env::args().skip(1);
    let command = args
        .next()
        .context("expected identity, check, execute, prove or verify")?;
    let mut options = BTreeMap::new();
    while let Some(key) = args.next() {
        ensure!(key.starts_with("--"), "expected --option value");
        let value = args.next().context("missing option value")?;
        ensure!(options.insert(key, value).is_none(), "duplicate CLI option");
    }
    let option = |key: &str| -> Result<&str> {
        options
            .get(key)
            .map(String::as_str)
            .with_context(|| format!("missing {key}"))
    };
    match command.as_str() {
        "identity" => print_json(
            serde_json::json!({"backend": BACKEND, "image_id": image_id(), "relation": zktee_relation::RELATION}),
        ),
        "check" | "execute" | "prove" => {
            let witness = read_witness(Path::new(option("--input")?))?;
            if command == "check" {
                let (journal, report) =
                    evaluate(&witness, |bytes| hex::encode(Sha256::digest(bytes)))
                        .map_err(anyhow::Error::msg)?;
                return print_json(
                    serde_json::json!({"mode": "native-check-not-a-proof", "journal": journal, "private_report": report}),
                );
            }
            let mut builder = ExecutorEnv::builder();
            builder.write(&witness)?;
            builder.session_limit(Some(32 * 1024 * 1024));
            let env = builder.build()?;
            let start = Instant::now();
            if command == "execute" {
                let info = default_executor().execute(env, ZKTEE_STATIC_ANALYZER_ELF)?;
                let journal: Journal = info.journal.decode()?;
                let segments: Vec<_> = info
                    .segments
                    .iter()
                    .map(|s| serde_json::json!({"po2": s.po2, "user_cycles": s.cycles}))
                    .collect();
                return print_json(
                    serde_json::json!({"mode": "guest-execution-not-a-proof", "journal": journal,
                    "elapsed_seconds": start.elapsed().as_secs_f64(), "user_cycles": info.cycles(), "segments": segments}),
                );
            }
            let output = Path::new(option("--output")?);
            ensure!(
                !output.exists() || fs::read_dir(output)?.next().is_none(),
                "proof destination must be empty"
            );
            // No bonsai feature is compiled, so no private witness is sent to a cloud prover.
            let info = default_prover().prove(env, ZKTEE_STATIC_ANALYZER_ELF)?;
            let prove_seconds = start.elapsed().as_secs_f64();
            ensure!(
                matches!(info.receipt.inner, InnerReceipt::Composite(_)),
                "expected a real composite STARK, never a fake receipt"
            );
            let verify_start = Instant::now();
            info.receipt.verify(ZKTEE_STATIC_ANALYZER_ID)?;
            let verify_seconds = verify_start.elapsed().as_secs_f64();
            let journal: Journal = info.receipt.journal.decode()?;
            let bytes = bincode::serialize(&info.receipt)?;
            let doc = ProofDocument {
                schema: "zktee/static-proof/v1".into(),
                backend: BACKEND.into(),
                image_id: image_id(),
                journal,
                proof_bytes: bytes.len(),
            };
            fs::create_dir_all(output)?;
            fs::write(output.join("receipt.bin"), &bytes)?;
            fs::write(output.join("proof.json"), serde_json::to_vec_pretty(&doc)?)?;
            let metrics = serde_json::json!({"prove_seconds": prove_seconds, "verify_seconds": verify_seconds,
                "proof_bytes": bytes.len(), "stats": info.stats,
                "zero_knowledge": true, "scope": "static IR validity and cost only; no inference or TEE claim"});
            fs::write(
                output.join("metrics.json"),
                serde_json::to_vec_pretty(&metrics)?,
            )?;
            print_json(serde_json::json!({"proof": doc, "metrics": metrics}))
        }
        "verify" => {
            let root = Path::new(option("--proof")?);
            let bytes = read_bounded(&root.join("receipt.bin"), 64 * 1024 * 1024)?;
            let doc: ProofDocument =
                serde_json::from_slice(&read_bounded(&root.join("proof.json"), 128 * 1024)?)?;
            ensure!(
                doc.schema == "zktee/static-proof/v1"
                    && doc.backend == BACKEND
                    && doc.image_id == image_id()
                    && doc.proof_bytes == bytes.len(),
                "proof metadata mismatch"
            );
            let receipt: Receipt = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(64 * 1024 * 1024)
                .reject_trailing_bytes()
                .deserialize(&bytes)?;
            ensure!(
                matches!(receipt.inner, InnerReceipt::Composite(_)),
                "fake or unsupported receipt kind"
            );
            let start = Instant::now();
            receipt.verify(ZKTEE_STATIC_ANALYZER_ID)?;
            let journal: Journal = receipt.journal.decode()?;
            ensure!(
                journal == doc.journal,
                "public JSON is not the proven journal"
            );
            ensure!(
                journal.schema == "zktee/zk-journal/v1"
                    && journal.relation == zktee_relation::RELATION
                    && journal.abi == zktee_relation::ABI
                    && journal.legal
                    && journal.policy_satisfied,
                "invalid public claim"
            );
            ensure!(
                journal.commitment == option("--commitment")?,
                "wrong model commitment"
            );
            ensure!(
                journal.policy_digest == option("--policy-digest")?,
                "wrong client policy"
            );
            ensure!(
                journal.disclosure == option("--disclosure")?,
                "wrong disclosure mode"
            );
            ensure!(
                matches!(
                    (journal.disclosure.as_str(), &journal.costs),
                    ("threshold", None) | ("exact", Some(_))
                ),
                "invalid cost disclosure"
            );
            print_json(
                serde_json::json!({"status": "static-zk-verified", "zero_knowledge": true,
                "hardware_attested": false, "inference_proven": false, "image_id": image_id(),
                "journal": journal, "verify_seconds": start.elapsed().as_secs_f64()}),
            )
        }
        _ => bail!("unknown command"),
    }
}
