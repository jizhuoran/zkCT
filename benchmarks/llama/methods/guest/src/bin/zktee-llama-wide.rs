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

// Exact first-fit plan for the checked BLOCK and HEAD. Widths below are
// BF16 payloads; uppercase letters in the comments denote aligned sizes.
fn plan(t: u64, d: u32, k: u32, f: u32, vocab: u32) -> (u64, u64) {
    let [d, k, f, v] = [d, k, f, vocab].map(|w| 2 * t * w as u64);
    // Candidates: embedding, Q/K/V, gate+up, product and full logits.
    // The remaining live sets are dominated because 0 < k <= d.
    let live = (d + 8 * t)
        .max(3 * d + 2 * k)
        .max(2 * d + 2 * f)
        .max(d + 3 * f)
        .max(d + v);
    let [d, k, f, v] = [d, k, f, v].map(|size| size.div_ceil(64) * 64);
    // Slot [0,D) holds the residual boundary state. Attention peaks at
    // 3D+2K and leaves the skip at 2D. Gate and SiLU end at 3D+2F;
    // up reuses gate. Product fits the hole [D,2D) iff F <= D.
    // In that case down starts at 3D, otherwise product ends at 3D+3F.
    let ffn = if f <= d {
        (3 * d + 2 * f).max(4 * d)
    } else {
        3 * d + 3 * f
    };
    let arena = (3 * d + 2 * k).max(ffn).max(2 * d + v);
    (arena, live)
}

fn check_repeats(repeats: &[u8], previous: &[u8]) {
    // The guest's memcmp compares one byte per iteration. Compare aligned
    // words instead, keeping the short unaligned prefix and suffix exact.
    let (prefix, words, suffix) = bytemuck::pod_align_to::<u8, u32>(repeats);
    let (prev_prefix, prev, prev_suffix) = bytemuck::pod_align_to::<u8, u32>(previous);
    assert!(prefix == prev_prefix && suffix == prev_suffix && words.len() == prev.len());
    let (chunks, rest) = words.as_chunks::<8>();
    let (previous, previous_rest) = prev.as_chunks::<8>();
    for (chunk, expected) in chunks.iter().zip(previous) {
        for i in 0..8 {
            assert!(chunk[i] == expected[i]);
        }
    }
    for (word, expected) in rest.iter().zip(previous_rest) {
        assert!(word == expected);
    }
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
    assert!((1..=256).contains(&layers) && (1..=32768).contains(&d));
    assert!((1..=131072).contains(&f) && (1..=262144).contains(&vocab));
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
    // The IR uses layer-local slots. Validate the first block, then compare
    // every remaining byte with the byte one block earlier. By induction this
    // enforces exactly the same shapes and opcodes in all L blocks.
    let body = bytes;
    let block_params = weights(&mut bytes, &shapes);
    code(&mut bytes, &BLOCK);
    let stride = body.len() - bytes.len();
    let repeat_len = (layers as usize - 1) * stride;
    let (repeats, tail) = bytes.split_at(repeat_len);
    check_repeats(repeats, &body[..repeat_len]);
    bytes = tail;
    let layers = layers as u64;
    params += layers * block_params;
    // Exactly two D-element RMSNorm scales are not projection matrices.
    let projections = block_params - 2 * d as u64;
    let matmul = t * (layers * projections + d as u64 * vocab as u64);
    let attention = layers * 2 * t * t * d as u64;
    let kv_bytes = layers * 4 * t * k as u64;
    params += weights(&mut bytes, &[[d, 0], [d, vocab]]);
    code(&mut bytes, &HEAD);
    assert!(bytes.is_empty());
    let (arena, live) = plan(t, d, k, f, vocab);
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
