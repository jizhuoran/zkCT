#![no_main]
// Structural certificates for three published workloads. An op fixes weight
// slots, arithmetic profile and input order. Each record also declares its
// output width. The attention node includes masking, softmax and PV.
use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};
risc0_zkvm::guest::entry!(main);

const NONE: u8 = 255;
type Node = [u32; 2];
fn node(op: u8, inputs: &[u8], width: u32) -> Node {
    let mut tag = [op, NONE, NONE, NONE];
    tag[1..1 + inputs.len()].copy_from_slice(inputs);
    [u32::from_le_bytes(tag), width]
}

// Peak visible activation elements per row. Slot 0 is the input, 1..n
// are outputs. Inputs and output coexist through the consuming instruction.
fn live(ops: &[Node], input: u32) -> u32 {
    let mut last = [0usize; 24];
    let mut sizes = [0u32; 24];
    sizes[0] = input;
    for (i, op) in ops.iter().enumerate() {
        sizes[i + 1] = op[1];
        for &src in &op[0].to_le_bytes()[1..] {
            if src != NONE {
                assert!(src as usize <= i);
                last[src as usize] = i + 1;
            }
        }
    }
    let mut high = 0;
    for i in 1..=ops.len() {
        let mut sum = sizes[i];
        for j in 0..i {
            if last[j] >= i {
                sum += sizes[j];
            }
        }
        high = high.max(sum);
    }
    high
}
fn consume(data: &mut &[u32], ops: &[Node]) {
    let (a, b) = data.split_at(ops.len() * 2);
    for (actual, expected) in a.chunks_exact(2).zip(ops) {
        assert!(actual[0] == expected[0] && actual[1] == expected[1]);
    }
    *data = b;
}

fn main() {
    let mut policy = [0u64; 3];
    let mut size = [0u32; 1];
    env::read_slice(&mut policy);
    env::read_slice(&mut size);
    let [t, lower, upper] = policy;
    assert!((72..=8192).contains(&size[0]) && size[0] % 4 == 0);
    let mut words = vec![0u32; size[0] as usize / 4];
    env::read_slice(&mut words);
    let mut bytes = b"zktee/comparison-ir/v1\0".to_vec();
    bytes.extend_from_slice(bytemuck::cast_slice(&words));
    let root = Impl::hash_bytes(&bytes);
    // salt[32], profile, L,D,F,H,Hkv,head_dim,V,quantization,window.
    // 0 as bit width denotes the demo's heterogeneous rounding profile.
    let header: [u32; 10] = words[8..18].try_into().unwrap();
    let [kind, l, d, f, h, g, w, v, bits, _] = header;
    let mut body = &words[18..];
    match kind {
        1 => {
            assert!(header == [1, 12, 768, 3072, 12, 12, 64, 50257, 12, 0]);
            assert!(matches!(t, 64 | 128 | 256 | 512));
        }
        2 => {
            assert!(header == [2, 18, 640, 2048, 4, 1, 256, 262144, 12, 512]);
            assert!(matches!(t, 64 | 128));
        }
        3 => {
            assert!(header == [3, 12, 768, 2304, 12, 12, 64, 0, 0, 0] && t == 30);
        }
        _ => panic!(),
    }
    let q = h * w;
    let k = g * w;
    // 1 token embedding, 2 learned position addition, 3 scaled embedding,
    // 4 hidden input. 5 LayerNorm, 6 RMSNorm, 7..9 Q/K/V, 10 MHA,
    // 11 O projection, 12 residual, 13 up, 14 GELU, 15 down.
    let mut peak = 0;
    if kind == 1 {
        let start = [node(1, &[0], d), node(2, &[1], d)];
        consume(&mut body, &start);
        peak = live(&start, 1);
    } else if kind == 2 {
        consume(&mut body, &[node(3, &[0], d)]);
        peak = d + 1;
    } else {
        consume(&mut body, &[node(4, &[], d)]);
    }
    let layer = match kind {
        1 => vec![
            node(5, &[0], d),
            node(7, &[1], q),
            node(8, &[1], k),
            node(9, &[1], k),
            node(10, &[2, 3, 4], q),
            node(11, &[5], d),
            node(12, &[0, 6], d),
            node(5, &[7], d),
            node(13, &[8], f),
            node(14, &[9], f),
            node(15, &[10], d),
            node(12, &[7, 11], d),
        ],
        // 16 per-head RMSNorm, 17/18 local/global RoPE, 19/20 local/full
        // GQA, 21 gate, 22 product. Every sixth layer has full attention.
        2 => vec![
            node(6, &[0], d),
            node(7, &[1], q),
            node(8, &[1], k),
            node(9, &[1], k),
            node(16, &[2], q),
            node(16, &[3], k),
            node(17, &[5], q),
            node(17, &[6], k),
            node(19, &[7, 8, 4], q),
            node(11, &[9], d),
            node(6, &[10], d),
            node(12, &[0, 11], d),
            node(6, &[12], d),
            node(21, &[13], f),
            node(14, &[14], f),
            node(13, &[13], f),
            node(22, &[15, 16], f),
            node(15, &[17], d),
            node(6, &[18], d),
            node(12, &[12, 19], d),
        ],
        // Demo has a fused QKV projection, rounding after all four FCs,
        // triangular attention and no added embedding, skips or vocabulary head.
        _ => vec![
            node(5, &[0], d),
            node(23, &[1], 3 * d),
            node(24, &[2], 3 * d),
            node(25, &[3], q),
            node(11, &[4], d),
            node(24, &[5], d),
            node(5, &[6], d),
            node(13, &[7], f),
            node(24, &[8], f),
            node(14, &[9], f),
            node(15, &[10], d),
            node(24, &[11], d),
        ],
    };
    peak = peak.max(live(&layer, d));
    let mut global = layer.clone();
    if kind == 2 {
        for i in [6, 7, 8] {
            global[i][0] += 1;
        }
    }
    for i in 1..=l {
        consume(
            &mut body,
            if kind == 2 && i % 6 == 0 {
                &global
            } else {
                &layer
            },
        );
    }
    if kind != 3 {
        let head = [
            node(if kind == 1 { 5 } else { 6 }, &[0], d),
            node(26, &[1], v),
            node(27, &[2], 1),
        ];
        consume(&mut body, &head);
        peak = peak.max(live(&head, d));
    }
    assert!(body.is_empty());
    let [l, d, f, q, k, v] = [l, d, f, q, k, v].map(u64::from);
    let ff = if kind == 2 { 3 } else { 2 };
    let mm = t * (l * (2 * d * (q + k) + ff * d * f) + d * v);
    let attention = if kind == 3 {
        l * q * t * (t + 1)
    } else {
        2 * l * q * t * t
    };
    // Only demo widths and row count are explicitly padded here. Its
    // attention retains 12 heads of 64 channels and uses a triangle.
    let padded = if kind == 3 {
        let s = t.next_power_of_two();
        let a = d.next_power_of_two();
        let b = f.next_power_of_two();
        l * (s * (a * (3 * d).next_power_of_two() + a * a + 2 * a * b) + q * s * (s + 1))
    } else {
        0
    };
    let macs = mm + attention;
    let high = t * u64::from(peak);
    assert!(macs >= lower && high <= upper);
    let prompt = if kind == 3 { t } else { t - 2 };
    env::commit_slice(root.as_bytes());
    env::commit_slice(&policy);
    env::commit_slice(&[
        macs,
        mm,
        attention,
        high,
        padded,
        prompt,
        kind as u64,
        bits as u64,
    ]);
}
