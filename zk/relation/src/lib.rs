//! This relation binds exact manifest bytes to the model commitment and independently
//! validates IR legality, decoder topology, resource accounting and client predicates.
//! No tensor values or inference are executed or proven.

use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const ABI: &str = "zktee/numpy-f32-dense-attention/v1";
pub const RELATION: &str = "zktee/static-ir-zk/v1";
const MAX_ELEMENTS: u64 = 100_000_000;
const MAX_BYTES: u64 = 512 * 1024 * 1024;
const MAX_INPUT_BYTES: usize = 8 * 1024 * 1024;
type Result<T> = std::result::Result<T, String>;

// Serde structs reject duplicate fields; maps need an explicit duplicate-key check.
fn unique_map<'de, D, V>(deserializer: D) -> std::result::Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct Unique<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> Visitor<'de> for Unique<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("unique object keys")
        }
        fn visit_map<M: MapAccess<'de>>(
            self,
            mut access: M,
        ) -> std::result::Result<Self::Value, M::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = access.next_entry::<String, V>()? {
                if out.insert(key, value).is_some() {
                    return Err(M::Error::custom("duplicate map key"));
                }
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(Unique(std::marker::PhantomData))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Witness {
    pub preimage: Vec<u8>,
    pub policy_json: Vec<u8>,
    pub reveal_cost: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Preimage {
    salt: String,
    manifest: Manifest,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    abi: String,
    ir: Ir,
    plan: Plan,
    #[serde(deserialize_with = "unique_map")]
    weight_digests: BTreeMap<String, String>,
    source_sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ir {
    schema: String,
    abi: String,
    input: Input,
    weights: Vec<Weight>,
    instructions: Vec<Node>,
    output: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    shape: Vec<u64>,
    dtype: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Weight {
    id: String,
    path: String,
    shape: Vec<u64>,
    dtype: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Node {
    id: String,
    op: String,
    args: Vec<String>,
    #[serde(deserialize_with = "unique_map")]
    attrs: BTreeMap<String, Value>,
    shape: Vec<u64>,
    dtype: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub schema: String,
    pub alignment: u64,
    pub arena_bytes: u64,
    pub peak_live_tensor_bytes: u64,
    #[serde(deserialize_with = "unique_map")]
    pub placements: BTreeMap<String, Placement>,
    pub excludes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Costs {
    pub logical_macs: u64,
    pub matmul_macs: u64,
    pub dense_attention_macs: u64,
    pub referenced_weight_bytes: u64,
    pub tensor_arena_bytes: u64,
    pub peak_live_tensor_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Journal {
    pub schema: String,
    pub relation: String,
    pub abi: String,
    pub commitment: String,
    pub policy_digest: String,
    pub disclosure: String,
    pub legal: bool,
    pub policy_satisfied: bool,
    pub costs: Option<Costs>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub costs: Costs,
    pub decoder_layers: u64,
    pub dead_instructions: u64,
    pub plan: Plan,
}

fn need(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}
fn hex_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}
fn product(xs: &[u64]) -> Result<u64> {
    xs.iter().try_fold(1u64, |a, b| {
        a.checked_mul(*b).ok_or_else(|| "integer overflow".into())
    })
}
fn shape(xs: &[u64]) -> Result<()> {
    need(
        (1..=2).contains(&xs.len()) && xs.iter().all(|v| *v > 0),
        "invalid tensor shape",
    )?;
    need(product(xs)? <= MAX_ELEMENTS, "tensor exceeds element limit")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Type {
    shape: Vec<u64>,
    dtype: String,
}
impl Type {
    fn bytes(&self) -> Result<u64> {
        product(&self.shape)?
            .checked_mul(if self.dtype == "int64" { 8 } else { 4 })
            .ok_or_else(|| "byte overflow".into())
    }
}

fn validate(ir: &Ir) -> Result<BTreeMap<String, Type>> {
    need(
        ir.schema == "zktee/ir/v1" && ir.abi == ABI,
        "unsupported IR ABI",
    )?;
    need(
        ir.input.id == "tokens" && ir.input.dtype == "int64" && ir.input.shape.len() == 1,
        "invalid token input",
    )?;
    shape(&ir.input.shape)?;
    need(
        ir.weights.len() <= 20_000 && ir.instructions.len() <= 20_000,
        "IR size limit exceeded",
    )?;
    let mut types = BTreeMap::new();
    types.insert(
        "tokens".into(),
        Type {
            shape: ir.input.shape.clone(),
            dtype: "int64".into(),
        },
    );
    let mut weight_bytes = 0u64;
    for w in &ir.weights {
        need(
            w.id.starts_with('w') && !types.contains_key(&w.id) && w.dtype == "float32",
            "invalid weight metadata",
        )?;
        let _ = &w.path; // Names carry no structural trust.
        shape(&w.shape)?;
        let typ = Type {
            shape: w.shape.clone(),
            dtype: w.dtype.clone(),
        };
        weight_bytes = weight_bytes
            .checked_add(typ.bytes()?)
            .ok_or("weight byte overflow")?;
        types.insert(w.id.clone(), typ);
    }
    need(
        weight_bytes <= MAX_BYTES,
        "weight payload exceeds prototype limit",
    )?;
    for (i, n) in ir.instructions.iter().enumerate() {
        need(
            n.id == format!("t{i}") && !types.contains_key(&n.id),
            "invalid instruction id",
        )?;
        let args: Vec<&Type> = n
            .args
            .iter()
            .map(|a| types.get(a).ok_or_else(|| "undefined argument".to_owned()))
            .collect::<Result<_>>()?;
        let expected = infer(n, &args)?;
        shape(&n.shape)?;
        need(
            expected
                == (Type {
                    shape: n.shape.clone(),
                    dtype: n.dtype.clone(),
                }),
            "declared shape/dtype mismatch",
        )?;
        types.insert(n.id.clone(), expected);
    }
    need(
        types.get(&ir.output).map(|t| t.dtype.as_str()) == Some("float32"),
        "invalid output",
    )?;
    Ok(types)
}

fn infer(n: &Node, args: &[&Type]) -> Result<Type> {
    let arity = match n.op.as_str() {
        "embedding" | "matmul" | "add" | "mul" | "rms_norm" => 2,
        "silu" => 1,
        "causal_attention" => 3,
        _ => return Err("unsupported op".into()),
    };
    need(args.len() == arity, "invalid operator arity")?;
    let keys: BTreeSet<&str> = n.attrs.keys().map(String::as_str).collect();
    let allowed: BTreeSet<&str> = match n.op.as_str() {
        "rms_norm" => ["eps"].into_iter().collect(),
        "causal_attention" => ["heads", "kv_heads"].into_iter().collect(),
        _ => BTreeSet::new(),
    };
    need(keys == allowed, "invalid operator attributes")?;
    let s: Vec<&Vec<u64>> = args.iter().map(|t| &t.shape).collect();
    if n.op == "embedding" {
        need(
            args[0].dtype == "int64"
                && args[1].dtype == "float32"
                && s[0].len() == 1
                && s[1].len() == 2,
            "invalid embedding",
        )?;
        return Ok(Type {
            shape: vec![s[0][0], s[1][1]],
            dtype: "float32".into(),
        });
    }
    need(
        args.iter().all(|a| a.dtype == "float32"),
        "operator requires float32",
    )?;
    let out = match n.op.as_str() {
        "matmul" => {
            need(
                s.iter().all(|x| x.len() == 2) && s[0][1] == s[1][0],
                "matmul shape mismatch",
            )?;
            vec![s[0][0], s[1][1]]
        }
        "add" | "mul" => {
            need(s[0] == s[1], "broadcasting is forbidden")?;
            s[0].clone()
        }
        "rms_norm" => {
            need(
                s[0].len() == 2 && s[1].as_slice() == [s[0][1]],
                "RMSNorm shape mismatch",
            )?;
            let eps = n.attrs["eps"].as_f64().ok_or("invalid RMSNorm epsilon")?;
            need(
                eps.is_finite() && eps > 0. && eps <= 1.,
                "invalid RMSNorm epsilon",
            )?;
            s[0].clone()
        }
        "causal_attention" => {
            let h = n.attrs["heads"].as_u64().ok_or("invalid GQA heads")?;
            let kh = n.attrs["kv_heads"].as_u64().ok_or("invalid GQA heads")?;
            need(
                h > 0 && kh > 0 && kh <= h && h % kh == 0,
                "invalid GQA heads",
            )?;
            need(
                s.iter().all(|x| x.len() == 2),
                "attention requires matrices",
            )?;
            let (t, d) = (s[0][0], s[0][1]);
            need(
                d % h == 0 && s[1].as_slice() == [t, d / h * kh] && s[1] == s[2],
                "attention shape mismatch",
            )?;
            need(
                product(&[t, t, h])? <= MAX_ELEMENTS,
                "attention workspace limit",
            )?;
            s[0].clone()
        }
        _ => s[0].clone(),
    };
    Ok(Type {
        shape: out,
        dtype: "float32".into(),
    })
}

fn live_ids(ir: &Ir) -> BTreeSet<String> {
    let mut live: BTreeSet<String> = [ir.output.clone()].into_iter().collect();
    for n in ir.instructions.iter().rev() {
        if live.contains(&n.id) {
            live.extend(n.args.iter().cloned());
        }
    }
    live
}

fn make_plan(ir: &Ir, types: &BTreeMap<String, Type>) -> Result<Plan> {
    let mut last: BTreeMap<String, i64> = types.keys().map(|k| (k.clone(), -1)).collect();
    for (i, n) in ir.instructions.iter().enumerate() {
        for a in &n.args {
            last.insert(a.clone(), i as i64);
        }
    }
    last.insert(ir.output.clone(), ir.instructions.len() as i64);
    let mut active: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut free: Vec<(u64, u64)> = Vec::new();
    let mut placements = BTreeMap::new();
    let (mut arena, mut peak) = (0u64, 0u64);
    for (i, n) in ir.instructions.iter().enumerate() {
        let dead: Vec<String> = active
            .keys()
            .filter(|k| last[*k] < i as i64)
            .cloned()
            .collect();
        for key in dead {
            free.push(active.remove(&key).unwrap());
        }
        free.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (off, size) in free {
            if let Some((old_off, old_size)) = merged.last_mut() {
                if *old_off + *old_size == off {
                    *old_size += size;
                    continue;
                }
            }
            merged.push((off, size));
        }
        free = merged;
        let payload = types[&n.id].bytes()?;
        let size = (payload + 63) / 64 * 64;
        let offset;
        if let Some(j) = free.iter().position(|(_, available)| *available >= size) {
            let (candidate, available) = free.remove(j);
            offset = candidate;
            if available > size {
                free.push((candidate + size, available - size));
            }
        } else {
            offset = arena;
            arena += size;
        }
        need(arena <= MAX_BYTES, "tensor arena exceeds prototype limit")?;
        active.insert(n.id.clone(), (offset, size));
        placements.insert(
            n.id.clone(),
            Placement {
                offset,
                size: payload,
            },
        );
        let mut live_bytes = active.keys().try_fold(0u64, |sum, k| -> Result<u64> {
            Ok(sum + types[k].bytes()?)
        })?;
        if last["tokens"] >= i as i64 {
            live_bytes += types["tokens"].bytes()?;
        }
        peak = peak.max(live_bytes);
    }
    Ok(Plan {
        schema: "zktee/tensor-arena/v1".into(),
        alignment: 64,
        arena_bytes: arena,
        peak_live_tensor_bytes: peak,
        placements,
        excludes: [
            "weights",
            "operator_scratch",
            "backend_workspace",
            "allocator_metadata",
            "device_memory",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
    })
}

struct Graph<'a> {
    nodes: BTreeMap<&'a str, &'a Node>,
    weights: BTreeMap<&'a str, &'a Weight>,
}
impl<'a> Graph<'a> {
    fn node(&self, id: &str, op: &str) -> Result<&'a Node> {
        let n = self
            .nodes
            .get(id)
            .ok_or_else(|| format!("expected {op} node"))?;
        need(n.op == op, "decoder topology mismatch")?;
        Ok(n)
    }
    fn mm(&self, id: &str) -> Result<&'a str> {
        let n = self.node(id, "matmul")?;
        need(
            self.weights.contains_key(n.args[1].as_str()),
            "projection must use a registered weight",
        )?;
        Ok(&n.args[0])
    }
    fn norm(&self, id: &str, expected: Option<&str>) -> Result<&'a str> {
        let n = self.node(id, "rms_norm")?;
        need(
            self.weights.contains_key(n.args[1].as_str()),
            "scale must be a weight",
        )?;
        if let Some(x) = expected {
            need(n.args[0] == x, "normalization disconnected")?;
        }
        Ok(&n.args[0])
    }
}

fn decoder_layers(ir: &Ir) -> Result<u64> {
    let g = Graph {
        nodes: ir.instructions.iter().map(|n| (n.id.as_str(), n)).collect(),
        weights: ir.weights.iter().map(|w| (w.id.as_str(), w)).collect(),
    };
    let head = g.node(&ir.output, "matmul")?;
    let mut tail = g.norm(g.mm(&ir.output)?, None)?;
    let mut layers = 0;
    while g.nodes.get(tail).map(|n| n.op.as_str()) == Some("add") {
        let addition = g.node(tail, "add")?;
        let (residual, down) = (&addition.args[0], &addition.args[1]);
        let prod = g.node(g.mm(down)?, "mul")?;
        let gate = &g.node(&prod.args[0], "silu")?.args[0];
        let gate_input = g.mm(gate)?;
        need(gate_input == g.mm(&prod.args[1])?, "SwiGLU inputs differ")?;
        g.norm(gate_input, Some(residual))?;
        let skip = g.node(residual, "add")?;
        let (before, projected) = (&skip.args[0], &skip.args[1]);
        let attn = g.node(g.mm(projected)?, "causal_attention")?;
        let normalized = g.mm(&attn.args[0])?;
        need(
            g.mm(&attn.args[1])? == normalized && g.mm(&attn.args[2])? == normalized,
            "Q/K/V inputs differ",
        )?;
        g.norm(normalized, Some(before))?;
        need(
            g.nodes[attn.args[0].as_str()].shape == g.nodes[normalized].shape,
            "query width mismatch",
        )?;
        layers += 1;
        tail = before;
    }
    let embed = g.node(tail, "embedding")?;
    need(
        embed.args[0] == "tokens" && g.weights.contains_key(embed.args[1].as_str()),
        "invalid decoder embedding",
    )?;
    need(layers > 0, "decoder requires at least one layer")?;
    need(
        head.shape[1] == g.weights[embed.args[1].as_str()].shape[0],
        "output vocabulary mismatch",
    )?;
    Ok(layers)
}

fn check_policy(policy: &BTreeMap<String, Value>, report: &Report, tokens: u64) -> Result<()> {
    let allowed = [
        "schema",
        "family",
        "input_tokens",
        "min_decoder_layers",
        "min_logical_macs",
        "max_logical_macs",
        "min_referenced_weight_bytes",
        "max_tensor_arena_bytes",
        "reject_dead_code",
    ];
    need(
        policy.keys().all(|k| allowed.contains(&k.as_str())),
        "unknown policy field",
    )?;
    need(
        policy.get("schema").and_then(Value::as_str) == Some("zktee/policy/v1")
            && policy.get("family").and_then(Value::as_str) == Some("dense-gqa-swiglu-decoder"),
        "unsupported policy",
    )?;
    for key in allowed
        .iter()
        .filter(|k| !["schema", "family", "reject_dead_code"].contains(k))
    {
        if let Some(value) = policy.get(*key) {
            need(value.as_u64().is_some(), "invalid policy threshold")?;
        }
    }
    let threshold =
        |name: &str, default| policy.get(name).and_then(Value::as_u64).unwrap_or(default);
    need(
        policy.contains_key("input_tokens") && threshold("input_tokens", 0) == tokens,
        "policy input length mismatch",
    )?;
    need(
        report.decoder_layers >= threshold("min_decoder_layers", 0),
        "min_decoder_layers failed",
    )?;
    need(
        report.costs.logical_macs >= threshold("min_logical_macs", 0),
        "min_logical_macs failed",
    )?;
    need(
        report.costs.logical_macs <= threshold("max_logical_macs", u64::MAX),
        "max_logical_macs failed",
    )?;
    need(
        report.costs.referenced_weight_bytes >= threshold("min_referenced_weight_bytes", 0),
        "min_referenced_weight_bytes failed",
    )?;
    need(
        report.costs.tensor_arena_bytes <= threshold("max_tensor_arena_bytes", 1u64 << 63),
        "max_tensor_arena_bytes failed",
    )?;
    let reject_dead = match policy.get("reject_dead_code") {
        Some(v) => v.as_bool().ok_or("invalid reject_dead_code")?,
        None => true,
    };
    need(
        !reject_dead || report.dead_instructions == 0,
        "dead instructions rejected",
    )
}

// Only this wrapper is publicly exported: parse, commitment binding, full validation,
// topology and policy checks must all succeed before a journal can be constructed.
pub fn evaluate(witness: &Witness, hash: impl Fn(&[u8]) -> String) -> Result<(Journal, Report)> {
    need(
        witness.preimage.len() <= MAX_INPUT_BYTES && witness.policy_json.len() <= 16_384,
        "witness size limit",
    )?;
    let preimage: Preimage =
        serde_json::from_slice(&witness.preimage).map_err(|e| e.to_string())?;
    // Wrapped map ensures duplicate policy keys are rejected, too.
    #[derive(Deserialize)]
    struct StrictPolicy(#[serde(deserialize_with = "unique_map")] BTreeMap<String, Value>);
    let policy: StrictPolicy =
        serde_json::from_slice(&witness.policy_json).map_err(|e| e.to_string())?;
    let m = &preimage.manifest;
    need(
        hex_digest(&preimage.salt) && hex_digest(&m.source_sha256),
        "invalid salt/source digest",
    )?;
    need(
        m.schema == "zktee/manifest/v1" && m.abi == ABI,
        "unsupported manifest ABI",
    )?;
    let types = validate(&m.ir)?;
    let expected_keys: BTreeSet<&String> = m.ir.weights.iter().map(|w| &w.id).collect();
    need(
        expected_keys == m.weight_digests.keys().collect()
            && m.weight_digests.values().all(|d| hex_digest(d)),
        "invalid weight digest set",
    )?;
    let plan = make_plan(&m.ir, &types)?;
    need(plan == m.plan, "noncanonical allocation plan")?;
    let live = live_ids(&m.ir);
    let (mut matmul, mut attention) = (0u64, 0u64);
    for n in &m.ir.instructions {
        if !live.contains(&n.id) {
            continue;
        }
        if n.op == "matmul" {
            let a = &types[&n.args[0]].shape;
            let b = &types[&n.args[1]].shape;
            matmul = matmul
                .checked_add(product(&[a[0], a[1], b[1]])?)
                .ok_or("MAC overflow")?;
        } else if n.op == "causal_attention" {
            attention = attention
                .checked_add(product(&[2, n.shape[0], n.shape[0], n.shape[1]])?)
                .ok_or("MAC overflow")?;
        }
    }
    let referenced_weight_bytes =
        m.ir.weights
            .iter()
            .filter(|w| live.contains(&w.id))
            .try_fold(0u64, |sum, w| -> Result<u64> {
                Ok(sum + types[&w.id].bytes()?)
            })?;
    let costs = Costs {
        logical_macs: matmul.checked_add(attention).ok_or("MAC overflow")?,
        matmul_macs: matmul,
        dense_attention_macs: attention,
        referenced_weight_bytes,
        tensor_arena_bytes: plan.arena_bytes,
        peak_live_tensor_bytes: plan.peak_live_tensor_bytes,
    };
    let report = Report {
        costs: costs.clone(),
        decoder_layers: decoder_layers(&m.ir)?,
        dead_instructions: m
            .ir
            .instructions
            .iter()
            .filter(|n| !live.contains(&n.id))
            .count() as u64,
        plan,
    };
    check_policy(&policy.0, &report, m.ir.input.shape[0])?;
    let mut commitment_preimage = b"zktee/model-commitment/v1\0".to_vec();
    commitment_preimage.extend_from_slice(&witness.preimage);
    let mut policy_preimage = b"zktee/policy/v1\0".to_vec();
    policy_preimage.extend_from_slice(&witness.policy_json);
    let journal = Journal {
        schema: "zktee/zk-journal/v1".into(),
        relation: RELATION.into(),
        abi: ABI.into(),
        commitment: hash(&commitment_preimage),
        policy_digest: hash(&policy_preimage),
        disclosure: if witness.reveal_cost {
            "exact"
        } else {
            "threshold"
        }
        .into(),
        legal: true,
        policy_satisfied: true,
        costs: witness.reveal_cost.then_some(costs),
    };
    Ok((journal, report))
}
