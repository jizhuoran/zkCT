#![no_main]
// Standalone profiles preserve the image ID for the first seven workloads.
// Same record encoding, commitment domain and disclosure as zktee-comparison.
use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};
risc0_zkvm::guest::entry!(main);

fn node(op: u8, inputs: &[u8], width: u32) -> [u32; 2] {
    let mut tag = [op, 255, 255, 255];
    tag[1..1 + inputs.len()].copy_from_slice(inputs);
    [u32::from_le_bytes(tag), width]
}

fn main() {
    let mut policy = [0u64; 3];
    let mut size = [0u32; 1];
    env::read_slice(&mut policy);
    env::read_slice(&mut size);
    let [t, lower, upper] = policy;
    assert!((72..=8192).contains(&size[0]) && size[0] % 8 == 0);
    let mut words = vec![0u32; size[0] as usize / 4];
    env::read_slice(&mut words);
    let mut preimage = b"zktee/comparison-ir/v1\0".to_vec();
    preimage.extend_from_slice(bytemuck::cast_slice(&words));
    let root = Impl::hash_bytes(&preimage);

    // Independent static profiles, no prior KV, all input positions produce logits.
    let header: [u32; 10] = words[8..18].try_into().unwrap();
    let [kind, l, d, f, _, _, _, v, bits, _] = header;
    let (norm, layer, ff, block_peak) = match kind {
        4 => {
            assert!(header == [4, 28, 4096, 16384, 16, 16, 256, 50400, 12, 0] && t == 2);
            // Shared LayerNorm, partial RoPE (64 channels/head), parallel
            // attention and MLP, then three-way residual. GELU holds two F rows.
            (
                5,
                vec![
                    node(5, &[0], d),
                    node(7, &[1], d),
                    node(8, &[1], d),
                    node(9, &[1], d),
                    node(28, &[2], d),
                    node(28, &[3], d),
                    node(10, &[5, 6, 4], d),
                    node(11, &[7], d),
                    node(13, &[1], f),
                    node(14, &[9], f),
                    node(15, &[10], d),
                    node(29, &[0, 8, 11], d),
                ],
                2,
                2 * d + 2 * f,
            )
        }
        5 => {
            assert!(header == [5, 32, 4096, 11008, 32, 32, 128, 32000, 10, 0] && t == 1);
            // Full RoPE, MHA and SwiGLU. The product holds residual + three F rows.
            (
                6,
                vec![
                    node(6, &[0], d),
                    node(7, &[1], d),
                    node(8, &[1], d),
                    node(9, &[1], d),
                    node(30, &[2], d),
                    node(30, &[3], d),
                    node(10, &[5, 6, 4], d),
                    node(11, &[7], d),
                    node(12, &[0, 8], d),
                    node(6, &[9], d),
                    node(21, &[10], f),
                    node(31, &[11], f),
                    node(13, &[10], f),
                    node(22, &[12, 13], f),
                    node(15, &[14], d),
                    node(12, &[9, 15], d),
                ],
                3,
                d + 3 * f,
            )
        }
        _ => panic!(),
    };
    let (ops, rest) = words[18..].as_chunks::<2>();
    assert!(rest.is_empty() && ops.len() == 1 + l as usize * layer.len() + 2);
    assert!(ops[0] == node(1, &[0], d));
    let (blocks, tail) = ops[1..].split_at(l as usize * layer.len());
    for block in blocks.chunks_exact(layer.len()) {
        for (actual, expected) in block.iter().zip(&layer) {
            assert!(actual == expected);
        }
    }
    assert!(tail == [node(norm, &[0], d), node(26, &[1], v)]);

    let peak = t * u64::from(block_peak.max(d + v));
    let [l, d, f, v] = [l, d, f, v].map(u64::from);
    let mm = t * (l * (4 * d * d + ff * d * f) + d * v);
    let attention = 2 * l * d * t * t;
    let macs = mm + attention;
    assert!(macs >= lower && peak <= upper);
    env::commit_slice(root.as_bytes());
    env::commit_slice(&policy);
    env::commit_slice(&[macs, mm, attention, peak, 0, t, kind as u64, bits as u64]);
}
