#![no_main]

use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};

risc0_zkvm::guest::entry!(main);

// Layer-local SSA. 0 is the incoming residual. The FFN consumes slot 12.
// Q/K scales are per head dimension. RoPE attributes are in the header.
const COMMON: [[u8; 4]; 12] = [
    [2, 0, 128, 0],
    [3, 1, 129, 0],
    [3, 1, 130, 0],
    [3, 1, 131, 0],
    [9, 2, 132, 0],
    [9, 3, 133, 0],
    [4, 5, 0, 0],
    [4, 6, 0, 0],
    [5, 7, 8, 4],
    [3, 9, 134, 0],
    [6, 0, 10, 0],
    [2, 11, 135, 0],
];
const DENSE: [[u8; 4]; 6] = [
    [3, 12, 136, 0],
    [7, 13, 0, 0],
    [3, 12, 137, 0],
    [8, 14, 15, 0],
    [3, 16, 138, 0],
    [6, 11, 17, 0],
];
// 10: FP32 router. 11: sigmoid, expert bias for selection only, top two
// scores per group, top four groups, eight distinct experts without dropping,
// normalized gathered scores scaled by 2.5. 12/13 use the SAME route for
// all three SwiGLU projections. 14: weighted sum. Shared FFN always runs.
const SPARSE: [[u8; 4]; 15] = [
    [10, 12, 136, 0],
    [11, 13, 137, 0],
    [12, 12, 14, 138],
    [7, 15, 0, 0],
    [12, 12, 14, 139],
    [8, 16, 17, 0],
    [13, 18, 14, 140],
    [14, 19, 14, 0],
    [3, 12, 141, 0],
    [7, 21, 0, 0],
    [3, 12, 142, 0],
    [8, 22, 23, 0],
    [3, 24, 143, 0],
    [6, 20, 25, 0],
    [6, 11, 26, 0],
];

fn take(bytes: &mut &[u8]) -> u32 {
    let (a, b) = bytes.split_at(4);
    *bytes = b;
    u32::from_le_bytes(a.try_into().unwrap())
}

fn consume(bytes: &mut &[u8], expected: &[u8]) {
    let (a, b) = bytes.split_at(expected.len());
    assert!(a == expected);
    *bytes = b;
}

// Check every byte after the first validated layer of a run. The two
// regions overlap by design. Strides are multiples of four.
fn repeat(bytes: &mut &[u8], count: u32, first: &[u8]) {
    let n = (first.len() - bytes.len()) * (count - 1) as usize;
    let (a, b) = bytes.split_at(n);
    let (p, x, s) = bytemuck::pod_align_to::<u8, u32>(a);
    let (q, y, t) = bytemuck::pod_align_to::<u8, u32>(&first[..n]);
    assert!(p == q && s == t && x.len() == y.len());
    let (chunks, rest) = x.as_chunks::<8>();
    let (previous, tail) = y.as_chunks::<8>();
    for (chunk, expected) in chunks.iter().zip(previous) {
        for i in 0..8 {
            assert!(chunk[i] == expected[i]);
        }
    }
    assert!(rest == tail);
    *bytes = b;
}

fn shape(bytes: &mut &[u8], rows: u32, cols: u32) -> u64 {
    assert!(take(bytes) == rows && take(bytes) == cols);
    rows as u64 * cols.max(1) as u64
}

// Return BF16 learned elements and matrix MACs per token. Router bias
// is an FP32 buffer, kept out of the learned count.
fn blocks(bytes: &mut &[u8], count: u32, d: u32, kv: u32, width: u32, sparse: bool) -> (u64, u64) {
    let start = *bytes;
    let mut params = 0;
    for (r, c) in [
        (d, 0),
        (d, d),
        (d, kv),
        (d, kv),
        (128, 0),
        (128, 0),
        (d, d),
        (d, 0),
    ] {
        params += shape(bytes, r, c);
    }
    let mut mm = params - 2 * d as u64 - 256;
    if sparse {
        let router = shape(bytes, d, 256);
        shape(bytes, 256, 0);
        params += router;
        mm += router;
        // A bank [256, rows, cols] defines independent, non-aliased slots.
        for (r, c) in [(d, width), (d, width), (width, d)] {
            assert!(take(bytes) == 256);
            let per_expert = shape(bytes, r, c);
            params += 256 * per_expert;
            mm += 8 * per_expert;
        }
    }
    // Ordinary dense FFN or the single always-on shared expert.
    for (r, c) in [(d, width), (d, width), (width, d)] {
        let elements = shape(bytes, r, c);
        params += elements;
        mm += elements;
    }
    consume(bytes, COMMON.as_flattened());
    consume(
        bytes,
        if sparse {
            SPARSE.as_flattened()
        } else {
            DENSE.as_flattened()
        },
    );
    repeat(bytes, count, start);
    (count as u64 * params, count as u64 * mm)
}

// First-fit in bytes per token, since every slot is 64-byte aligned even
// at T=1. Each pair is (output size, last consumer). The last skip reuses
// offset zero and each layer leaves only its own residual alive.
fn plan(d: u32, kv: u32, f: u32, h: u32, v: u32) -> (u32, u32) {
    let (d, k, f, h, v) = (2 * d, 2 * kv, 2 * f, 2 * h, 2 * v);
    let mut arena = 2 * d + v;
    let mut live = d + v;
    for sparse in [false, true] {
        let end = if sparse { 27 } else { 18 };
        let common = [
            (d, 11),
            (d, 4),
            (d, 5),
            (k, 6),
            (k, 9),
            (d, 7),
            (k, 8),
            (d, 9),
            (k, 9),
            (d, 10),
            (d, 11),
            (d, end),
            (d, if sparse { 23 } else { 15 }),
        ];
        let dense = [(f, 14), (f, 16), (f, 16), (f, 17), (d, 18), (d, 18)];
        let moe = [
            (4 * 256, 14),
            (8 * 8, 20),
            (8 * h, 16),
            (8 * h, 18),
            (8 * h, 18),
            (8 * h, 19),
            (8 * d, 20),
            (d, 26),
            (h, 22),
            (h, 24),
            (h, 24),
            (h, 25),
            (d, 26),
            (d, 27),
            (d, 27),
        ];
        let tail = if sparse { &moe[..] } else { &dense[..] };
        let mut active = Vec::with_capacity(8);
        for (i, &(size, last)) in common.iter().chain(tail).enumerate() {
            active.retain(|&(_, _, until)| until >= i);
            let mut used = size;
            let mut off = if i == 0 || i == end { 0 } else { d };
            let mut pos = 0;
            for &(start, len, _) in &active {
                used += len;
                if off + size > start {
                    off = off.max(start + len);
                    pos += 1;
                }
            }
            assert!(i != end || off == 0);
            active.insert(pos, (off, size, last));
            arena = arena.max(off + size);
            live = live.max(used);
        }
    }
    (arena, live)
}

fn main() {
    let mut policy = [0u64; 3];
    env::read_slice(&mut policy);
    let [t, min_macs, max_arena] = policy;
    let mut length = [0u32];
    env::read_slice(&mut length);
    assert!((104..=65536).contains(&length[0]));
    let mut preimage = b"zktee/ling-moe-ir/v1\0".to_vec();
    let prefix = preimage.len();
    preimage.resize(prefix + length[0] as usize, 0);
    env::read_slice(&mut preimage[prefix..]);
    let root = Impl::hash_bytes(&preimage);
    let mut bytes = &preimage[prefix + 32..];
    let [layers, d, f, heads, kv_heads, v, theta, max_t, dense, h] =
        core::array::from_fn(|_| take(&mut bytes));
    // Bounded dimensions keep products below u64::MAX and per-token
    // allocations below u32::MAX. No arbitrary routers or variable fanout.
    assert!((2..=256).contains(&layers) && dense > 0 && dense < layers);
    assert!(
        (1..=128).contains(&heads) && d == 128 * heads && kv_heads > 0 && heads % kv_heads == 0
    );
    assert!([f, h, v]
        .iter()
        .all(|&x| x >= 32 && x <= 262144 && x % 32 == 0));
    assert!(theta == 600000 && t > 0 && t <= max_t as u64 && max_t <= 8192);
    // E, k, shared, groups, selected groups, declared RoPE width, eps, scale
    for attr in [256, 8, 1, 8, 4, 64, 1e-6f32.to_bits(), 2.5f32.to_bits()] {
        assert!(take(&mut bytes) == attr);
    }
    let kv = kv_heads * 128;
    let embed = shape(&mut bytes, v, d);
    consume(&mut bytes, &[1, 255, 128, 0]);
    let (pd, md) = blocks(&mut bytes, dense, d, kv, f, false);
    let (pm, mm) = blocks(&mut bytes, layers - dense, d, kv, h, true);
    let norm = shape(&mut bytes, d, 0);
    let readout = shape(&mut bytes, d, v);
    consume(&mut bytes, &[2, 0, 128, 0, 3, 1, 129, 0]);
    assert!(bytes.is_empty());
    let params = embed + pd + pm + norm + readout;
    let payload = 2 * params + 4 * 256 * (layers - dense) as u64;
    let matmul = t * (md + mm + readout);
    let attention = 2 * layers as u64 * t * t * d as u64;
    let kv_bytes = 4 * layers as u64 * t * kv as u64;
    let (arena, live) = plan(d, kv, f, h, v);
    let arena = t * arena as u64;
    let macs = matmul + attention;
    assert!(macs >= min_macs && arena <= max_arena);
    env::commit_slice(root.as_bytes());
    env::commit_slice(&policy);
    env::commit_slice(&[
        macs,
        matmul,
        attention,
        params,
        payload,
        kv_bytes,
        t * live as u64,
        arena,
    ]);
}
