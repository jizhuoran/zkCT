"""Checks for native-shape certificates and verifier binding."""
import os
from pathlib import Path
import subprocess

import pytest

from benchmarks.comparison.summarize import verify
from benchmarks.comparison.workload import CASES, MODELS, compile_graph
from benchmarks.llama.run import BIN, cpu_env, run_host


@pytest.mark.parametrize('name,t,bits,mm,attn,peak', [
    ('gpt-j-6b', 2, 12, 2*(28*12*4096**2+4096*50400), 28*2*4096*4, 2*(4096+50400)),
    ('llama-2-7b', 1, 10, 32*(4*4096**2+3*4096*11008)+4096*32000, 32*2*4096, 4096+3*11008),
])
def test_short_profiles(name, t, bits, mm, attn, peak):
    _, claims = compile_graph(name, t, bytes(32))
    assert claims['prompt_tokens'] == t
    assert claims['quantization_bits'] == bits
    assert claims['logical_macs'] == mm+attn
    assert claims['peak_live_elements'] == peak


@pytest.mark.skipif(not BIN.is_file(), reason='build benchmark first')
@pytest.mark.parametrize('name,t,block,field', [
    ('gpt-j-6b', 2, 12, 5),  # first layer partial RoPE
    ('llama-2-7b', 1, 16, 12),  # SiLU
])
def test_short_guest_binds_graph_and_length(tmp_path, name, t, block, field):
    raw, claims = compile_graph(name, t, bytes(32))
    path = tmp_path/'input'
    path.write_bytes(raw)
    env = cpu_env(2)
    cmd = ('--short-inputs', 'execute', path)
    policy = (claims['logical_macs'], claims['peak_live_elements'], '-')
    assert run_host(env, *cmd, t, *policy)['journal'] == claims
    with pytest.raises(subprocess.CalledProcessError):
        run_host(env, *cmd, t+1, *policy)
    for offset in (32+8*4, 72+8*field, 72+8*(1+block)+1, -4):
        altered = bytearray(raw)
        altered[offset] ^= 1
        path.write_bytes(altered)
        with pytest.raises(subprocess.CalledProcessError):
            run_host(env, *cmd, t, *policy)


@pytest.mark.parametrize('name,t', CASES)
def test_projection_and_sequence_convention(name, t):
    raw, claims = compile_graph(name, t, bytes(32))
    assert raw == compile_graph(name, MODELS[name][1][0], bytes(32))[0]
    assert claims['prompt_tokens'] == (30 if name == 'zkgpt-demo' else t-2)
    if name == 'gpt2':
        assert claims['matmul_macs'] == t*(12*12*768**2 + 768*50257)
        assert claims['attention_macs'] == 24*768*t*t
        assert claims['peak_live_elements'] == t*(768+50257)
    elif name == 'gemma3':
        assert claims['matmul_macs'] == t*640*(18*(2048+512+3*2048)+262144)
        assert claims['attention_macs'] == 36*1024*t*t
        assert claims['peak_live_elements'] == t*(640+262144)
    else:
        assert claims['logical_macs'] == 12*(30*10*768**2+30*31*768)
        assert claims['demo_padded_macs'] == 12*(32*13*1024**2+32*33*768)
        assert claims['quantization_bits'] == 0


@pytest.mark.skipif(not BIN.is_file(), reason='build benchmark first')
@pytest.mark.parametrize('name,change', [
    ('gpt2','precision'), ('gpt2','position'), ('gemma3','head_dim'),
    ('gemma3','rope'), ('gemma3','operand'), ('zkgpt-demo','round'),
    ('zkgpt-demo','trailing'), ('gpt2','mac'), ('gemma3','live'), ('zkgpt-demo','length'),
])
def test_bad_structure_or_policy(tmp_path, name, change):
    t = MODELS[name][1][0]
    raw, claims = compile_graph(name, t, bytes(32))
    buf = bytearray(raw)
    offsets = {'precision': 32+4*8, 'position': 72+8, 'head_dim': 32+4*6,
               'rope': 72+8*(1+5*20+6), 'operand': 72+8*(1+8)+2, 'round': -8}
    if change in offsets:
        buf[offsets[change]] ^= 1
    if change == 'trailing':
        buf.extend(bytes(4))
    path = tmp_path/'graph.bin'
    path.write_bytes(buf)
    with pytest.raises(subprocess.CalledProcessError):
        run_host(cpu_env(2), '--comparison', 'execute', path, t+(change == 'length'),
                 claims['logical_macs']+(change == 'mac'), claims['peak_live_elements']-(change == 'live'), '-')


@pytest.mark.skipif(not os.environ.get('ZKTEE_COMPARE_RUN'), reason='supply existing comparison receipts')
def test_real_receipts():
    out = Path(os.environ['ZKTEE_COMPARE_RUN'])
    rows = verify(out)
    assert len(rows) == 7
    r = rows[0]
    receipt = out/'gpt2-t64/r1/receipt.bin'
    for mode, root in [(['--comparison'], '00'*32), ([], r['commitment'])]:
        with pytest.raises(subprocess.CalledProcessError):
            run_host(cpu_env(2), *mode, 'verify', receipt, 64, r['logical_macs'], r['peak_live_elements'], root)
