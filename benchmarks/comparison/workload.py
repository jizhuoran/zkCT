"""Static, logical operator graphs. No baseline binaries or weights required."""
import hashlib
import struct

# profile, layers, hidden, FFN, heads, KV heads, head width, vocab, quantization, window
MODELS = {
    'gpt2': ((1, 12, 768, 3072, 12, 12, 64, 50257, 12, 0), (64, 128, 256, 512)),
    'gemma3': ((2, 18, 640, 2048, 4, 1, 256, 262144, 12, 512), (64, 128)),
    'zkgpt-demo': ((3, 12, 768, 2304, 12, 12, 64, 0, 0, 0), (30,)),
}
CASES = [(m, t) for m, (_, seq) in MODELS.items() for t in seq]
SHORT_MODELS = {
    'gpt-j-6b': ((4, 28, 4096, 16384, 16, 16, 256, 50400, 12, 0), (2,)),
    'llama-2-7b': ((5, 32, 4096, 11008, 32, 32, 128, 32000, 10, 0), (1,)),
}
SHORT_CASES = [(m, t) for m, (_, seq) in SHORT_MODELS.items() for t in seq]
OPS = ('reserved embed pos scaled_embed hidden ln rms q k v mha out add up gelu down '
       'head_rms local_rope global_rope local_gqa full_gqa gate mul qkv round tri head argmax '
       'rope64 add3 rope128 silu').split()
DOMAIN = b'zktee/comparison-ir/v1\0'


def suite(short_inputs):
    if short_inputs:
        return '--short-inputs', SHORT_MODELS, SHORT_CASES
    return '--comparison', MODELS, CASES


def compile_graph(name, t, salt):
    """Emit layer-local records while retaining a separate global DAG for accounting."""
    header, lengths = (SHORT_MODELS if name in SHORT_MODELS else MODELS)[name]
    if t not in lengths or len(salt) != 32:
        raise ValueError('unsupported workload or salt')
    family, layers, d, f, heads, groups, head_dim, vocab, bits, window = header
    q_width, k_width = heads * head_dim, groups * head_dim
    raw = bytearray(salt + struct.pack('<10I', *header))
    nodes = [('token', (), 1)]
    slots = [0]

    def op(code, width, *args):
        local = [slots.index(a) for a in args]
        raw.extend(struct.pack('<4BI', OPS.index(code), *local, *([255]*(3-len(local))), width))
        slots.append(len(nodes))
        nodes.append((code, args, width))
        return len(nodes)-1

    if family == 1:
        x = op('pos', d, op('embed', d, 0))
    elif family == 2:
        x = op('scaled_embed', d, 0)
    elif family in (4, 5):
        x = op('embed', d, 0)
    else:
        x = op('hidden', d)
    for i in range(1, layers+1):
        slots = [x]
        if family == 3:
            n = op('ln', d, x)
            qkv = op('round', 3*d, op('qkv', 3*d, n))
            a = op('tri', d, qkv)
            y = op('round', d, op('out', d, a))
            u = op('round', f, op('up', f, op('ln', d, y)))
            x = op('round', d, op('down', d, op('gelu', f, u)))
            continue
        n = op('ln' if family in (1, 4) else 'rms', d, x)
        q, k, v = op('q', q_width, n), op('k', k_width, n), op('v', k_width, n)
        if family == 2:
            local = i % 6 != 0
            rope = 'local_rope' if local else 'global_rope'
            q, k = op('head_rms', q_width, q), op('head_rms', k_width, k)
            q, k = op(rope, q_width, q), op(rope, k_width, k)
            attention = 'local_gqa' if local else 'full_gqa'
        else:
            attention = 'mha'
            if family in (4, 5):
                rope = 'rope64' if family == 4 else 'rope128'
                q, k = op(rope, q_width, q), op(rope, k_width, k)
        a = op('out', d, op(attention, q_width, q, k, v))
        if family == 4:
            branch = op('down', d, op('gelu', f, op('up', f, n)))
            x = op('add3', d, x, a, branch)
            continue
        y = op('add', d, x, op('rms', d, a) if family == 2 else a)
        if family == 1:
            z = op('gelu', f, op('up', f, op('ln', d, y)))
        else:
            n = op('rms', d, y)
            activation = 'silu' if family == 5 else 'gelu'
            z = op('mul', f, op(activation, f, op('gate', f, n)), op('up', f, n))
        z = op('down', d, z)
        x = op('add', d, y, op('rms', d, z) if family == 2 else z)
    if family != 3:
        slots = [x]
        logits = op('head', vocab, op('ln' if family in (1, 4) else 'rms', d, x))
        if family in (1, 2):
            op('argmax', 1, logits)

    # Traverse the expanded graph, independent of the Rust template formulas.
    def pad(n):
        return 1 << (n-1).bit_length()

    last = {arg: i for i, (_, args, _) in enumerate(nodes) for arg in args}
    active = {}
    mm = attention_macs = padded = peak = 0
    for i, (code, args, width) in enumerate(nodes):
        active = {j: size for j, size in active.items() if last.get(j, -1) >= i}
        active[i] = width*t
        peak = max(peak, sum(active.values()))
        if code in ('q', 'k', 'v', 'out', 'up', 'down', 'gate', 'head', 'qkv'):
            inputs = nodes[args[0]][2]
            mm += t*inputs*width
            if family == 3:
                padded += pad(t)*pad(inputs)*pad(width)
        elif code == 'tri':
            for length in range(1, pad(t)+1):
                padded += 2*length*width
                if length <= t:
                    attention_macs += 2*length*width
        elif code in ('local_gqa', 'full_gqa', 'mha'):
            attention_macs += 2*t*(min(t, window) if code == 'local_gqa' else t)*width
    cost = dict(logical_macs=mm+attention_macs, matmul_macs=mm, attention_macs=attention_macs,
                peak_live_elements=peak, demo_padded_macs=padded,
                prompt_tokens=t-2 if family in (1, 2) else t, profile=family, quantization_bits=bits)
    root = hashlib.sha256(DOMAIN + raw).hexdigest()
    return bytes(raw), dict(cost, commitment=root, tokens=t, min_logical_macs=mm+attention_macs,
                            max_live_elements=peak)
