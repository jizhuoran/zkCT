#![no_main]

use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};

risc0_zkvm::guest::entry!(main);

// Each instruction has one opcode and three operand bytes. Local activation 0
// is the previous block's output. Weight IDs 128..136 are local to each layer.
// The header fixes all attention/RoPE attributes. RMS epsilon is always 1e-5.
const EMBED: [u8; 4] = [1, 255, 128, 0];
const BLOCK: [[u8; 4]; 16] = [
    [2, 0, 128, 0],  // attention RMSNorm
    [3, 1, 129, 0],  // Q
    [3, 1, 130, 0],  // K
    [3, 1, 131, 0],  // V
    [4, 2, 0, 0],    // RoPE(Q)
    [4, 3, 0, 0],    // RoPE(K)
    [5, 5, 6, 4],    // causal MHA/GQA
    [3, 7, 132, 0],  // O
    [6, 0, 8, 0],    // skip
    [2, 9, 133, 0],  // FFN RMSNorm
    [3, 10, 134, 0], // gate
    [7, 11, 0, 0],   // SiLU
    [3, 10, 135, 0], // up
    [8, 12, 13, 0],  // multiply
    [3, 14, 136, 0], // down
    [6, 9, 15, 0],   // skip
];
const HEAD: [[u8; 4]; 2] = [[2, 0, 128, 0], [3, 1, 129, 0]];

fn take_u32(bytes: &mut &[u8]) -> u32 {
    let (a, b) = bytes.split_at(4);
    *bytes = b;
    u32::from_le_bytes(a.try_into().unwrap())
}

// Explicit shape descriptors. A vector is represented by (length, 0).
fn weights(bytes: &mut &[u8], shapes: &[[u32; 2]]) -> u64 {
    let mut elements = 0;
    for &[rows, cols] in shapes {
        assert!(take_u32(bytes) == rows && take_u32(bytes) == cols);
        elements += rows as u64 * cols.max(1) as u64;
    }
    elements
}

fn code(bytes: &mut &[u8], expected: &[[u8; 4]]) {
    let (body, rest) = bytes.split_at(expected.len() * 4);
    assert!(body == expected.as_flattened());
    *bytes = rest;
}

// First-fit over currently live intervals. Reserve slot 0 for the incoming
// hidden state and reuse it for the output only after its last read. A new
// layer therefore has exactly the same boundary state as the previous one.
fn plan(ops: &[[u8; 4]], widths: &[u32], t: u64, loop_body: bool) -> (u64, u64) {
    let mut last = [0usize; 17];
    let mut offsets = [0u64; 17];
    let mut sizes = [0u64; 17];
    for (i, op) in ops.iter().enumerate() {
        let arity = match op[0] {
            4 | 7 => 1,
            5 => 3,
            _ => 2,
        };
        for &src in &op[1..=arity] {
            if src < 128 {
                assert!(src as usize <= i);
                last[src as usize] = i + 1;
            }
        }
    }
    let aligned = |n: u64| n.div_ceil(64) * 64;
    sizes[0] = 2 * t * widths[0] as u64;
    let base = aligned(sizes[0]);
    let (mut high, mut peak) = (base, sizes[0]);
    for i in 1..=ops.len() {
        let size = 2 * t * widths[i] as u64;
        let mut live = size;
        for j in 0..i {
            if last[j] >= i {
                live += sizes[j];
            }
        }
        peak = peak.max(live);
        let mut pos = base;
        if loop_body && i == ops.len() {
            assert!(last[0] < i && size == sizes[0]);
            pos = 0;
        } else {
            // Restart the scan after moving right, since offsets need not be sorted.
            loop {
                let mut next = pos;
                for j in 1..i {
                    if last[j] >= i && offsets[j] < pos + aligned(size) {
                        next = next.max(offsets[j] + aligned(sizes[j]));
                    }
                }
                if next == pos {
                    break;
                }
                pos = next;
            }
        }
        offsets[i] = pos;
        sizes[i] = size;
        high = high.max(pos + aligned(size));
    }
    (high, peak)
}

fn main() {
    // Public conditions are authenticated directly as the first journal fields.
    let mut policy = [0u64; 3];
    env::read_slice(&mut policy);
    let [t, min_macs, max_arena] = policy;
    let mut length = [0u32];
    env::read_slice(&mut length);
    assert!((64..=65536).contains(&length[0]));
    let mut preimage = b"zktee/llama-bf16-ir/v1\0".to_vec();
    let prefix = preimage.len();
    preimage.resize(prefix + length[0] as usize, 0);
    env::read_slice(&mut preimage[prefix..]);
    let commitment = Impl::hash_bytes(&preimage);
    let mut bytes = &preimage[prefix + 32..]; // Skip the private salt.
    let [layers, d, f, heads, kv, vocab, theta, max_t] =
        core::array::from_fn(|_| take_u32(&mut bytes));
    assert!((1..=256).contains(&layers) && (1..=16384).contains(&d));
    assert!((1..=65536).contains(&f) && (1..=262144).contains(&vocab));
    assert!(heads > 0 && kv > 0 && heads % kv == 0 && d % heads == 0);
    assert!(d / heads % 2 == 0 && theta > 0);
    assert!(0 < t && t <= max_t as u64 && max_t <= 8192);
    let k = d / heads * kv;
    // Header and length bounds keep all products and sums below u64::MAX.
    let shapes = [
        [d, 0],
        [d, d],
        [d, k],
        [d, k],
        [d, d],
        [d, 0],
        [d, f],
        [d, f],
        [f, d],
    ];
    let mut params = weights(&mut bytes, &[[vocab, d]]);
    code(&mut bytes, &[EMBED]);
    let mut matmul = 0;
    let mut attention = 0;
    let mut kv_bytes = 0;
    for _ in 0..layers {
        params += weights(&mut bytes, &shapes);
        code(&mut bytes, &BLOCK);
        // Every matrix in the validated block is used exactly once, with T rows.
        for [m, n] in shapes {
            matmul += t * m as u64 * n as u64;
        }
        attention += 2 * t * t * d as u64;
        kv_bytes += 4 * t * k as u64;
    }
    params += weights(&mut bytes, &[[d, 0], [d, vocab]]);
    code(&mut bytes, &HEAD);
    assert!(bytes.is_empty());
    matmul += t * d as u64 * vocab as u64;
    // All layers were checked against this same shape-preserving block.
    let widths = [d, d, d, k, k, d, k, d, d, d, d, f, f, f, f, d, d];
    let (body_arena, body_peak) = plan(&BLOCK, &widths, t, true);
    let (head_arena, head_peak) = plan(&HEAD, &[d, d, vocab], t, false);
    let arena = body_arena.max(head_arena);
    let live = body_peak.max(head_peak).max(t * (8 + 2 * d as u64));
    let macs = matmul + attention;
    assert!(macs >= min_macs && arena <= max_arena);
    env::commit_slice(commitment.as_bytes());
    env::commit_slice(&policy);
    env::commit_slice(&[
        macs,
        matmul,
        attention,
        params,
        2 * params,
        kv_bytes,
        live,
        arena,
    ]);
}
