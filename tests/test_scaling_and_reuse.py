"""Published model matrix, exact prefill replay and legacy checker regressions."""
import json
import os
from pathlib import Path
from dataclasses import asdict
import subprocess

import pytest

from benchmarks.llama.program import Model, compile_program, commitment
from benchmarks.llama import ling
from benchmarks.llama.replay import LENGTHS, requests, replay
from benchmarks.llama.run import BIN, fixtures, run_host
from zktee.common import read_json
from zktee.zkproof import _environment


def test_only_width_bounds_differ_from_pinned_optimized_guest():
    # Keep the older Rust source frozen: even a refactor can invalidate its receipts.
    folder = Path(__file__).parents[1]/'benchmarks/llama/methods/guest/src/bin'
    old = (folder/'zktee-llama-optimized.rs').read_text()
    wide = (folder/'zktee-llama-wide.rs').read_text()
    assert wide == old.replace('1..=16384).contains(&d)', '1..=32768).contains(&d)').replace(
        '1..=65536).contains(&f)', '1..=131072).contains(&f)')


def test_same_graph_at_all_widths_and_lengths():
    matrix = fixtures(width=True)
    contexts = fixtures(width_context=True)
    assert len(matrix) == 6 and len(contexts) == 2
    roots = set()
    for name, (model, _) in matrix.items():
        assert model.layers == 126 and model.ffn*4 == model.hidden*13
        assert model.heads*128 == model.hidden and model.kv_heads == 8
        base, cost = compile_program(model, 128, bytes(32))
        assert len(base) == 17236
        roots.add(commitment(base))
        if name in contexts:
            m, lengths = contexts[name]
            assert m == model and lengths == (512, 2048, 8192)
            for t in lengths:
                program, values = compile_program(m, t, bytes(32))
                assert program == base and values['parameters'] == cost['parameters']
                assert values['kv_payload_bytes'] == cost['kv_payload_bytes']*t//128
                assert values['matmul_macs'] == cost['matmul_macs']*t//128
                assert values['dense_attention_macs'] == cost['dense_attention_macs']*(t//128)**2
    assert len(roots) == 6


@pytest.mark.skipif(not BIN.is_file(), reason="build the Llama verifier")
def test_large_shape_is_fully_checked(tmp_path):
    env = _environment()
    m = fixtures(width=True)['width-d26624'][0]
    raw, result = compile_program(m, 8192, bytes(32))
    assert result['parameters'] == 1_063_140_116_480
    assert result['logical_macs'] > 2**53 and result['tensor_arena_bytes'] > 2**32
    path = tmp_path/'private'
    path.write_bytes(raw)
    mac, arena = result['logical_macs'], result['tensor_arena_bytes']
    args = ('execute', path, 8192, mac, arena, '-')
    assert result.items() <= run_host(env, *args, wide=True)['journal'].items()
    with pytest.raises(subprocess.CalledProcessError):
        run_host(env, *args)
    for lower, upper in [(mac + 1, arena), (mac, arena-1)]:
        with pytest.raises(subprocess.CalledProcessError):
            run_host(env, 'execute', path, 8192, lower, upper, '-', wide=True)
    for offset in [76+63*136, 76+125*136+75]:
        changed = bytearray(raw)
        changed[offset] ^= 1
        path.write_bytes(changed)
        with pytest.raises(subprocess.CalledProcessError):
            run_host(env, *args, wide=True)


@pytest.mark.skipif(not BIN.is_file(), reason="build the Llama verifier")
def test_wide_upper_bound_arithmetic(tmp_path):
    path = tmp_path/'max'
    # Maximize K as well as both matrix dimensions to bound all products.
    for d, f in [(32768, 131072), (32770, 131072), (32768, 131073)]:
        m = Model(256, d, f, 1, 1, 262144, 500000, 8192)
        raw, result = compile_program(m, 8192, bytes(32))
        assert max(result.values()) < 2**64
        path.write_bytes(raw)
        args = ('execute', path, 8192, 0, 2**64-1, '-')
        if d == 32768 and f == 131072:
            assert result.items() <= run_host(_environment(), *args, wide=True)['journal'].items()
        else:
            with pytest.raises(subprocess.CalledProcessError):
                run_host(_environment(), *args, wide=True)


@pytest.mark.skipif(not os.environ.get('ZKTEE_WIDTH_RUN'), reason='requires a completed width run')
def test_verifier_does_not_accept_other_guest_id():
    source = Path(os.environ['ZKTEE_WIDTH_RUN'])
    case = read_json(source/'cases.json')[0]
    receipt = source/f"{case['model']}-t128"/'r1/receipt.bin'
    args = ('verify', receipt, *case['limits'], case['expected']['commitment'])
    assert run_host(_environment(), *args, wide=True)['journal'] == case['expected']
    with pytest.raises(subprocess.CalledProcessError):
        run_host(_environment(), *args)


def test_trace_seed_lengths_and_coverage():
    traces = dict(requests())
    assert traces == dict(requests())
    for name, ts in traces.items():
        assert len(ts) == 1000 and sum(ts) == 512000
        assert set(ts) <= set(LENGTHS[name])
        if name != 'integers':
            assert set(ts) == set(LENGTHS[name])
    assert len(set(traces['integers'])) > len(set(traces['grid']))


def test_proof_once_per_exact_key_and_client_caches():
    cases = {t: dict(key=('id','root',t,10,100), measured=t==10, prove_s=t,
                     verify_ms=2) for t in (10,11)}
    res = list(replay('test', [10,10,10,11,11], cases, clients=2))
    assert [r['server_miss'] for r in res] == [1,0,0,1,0]
    assert [r['client_miss'] for r in res] == [1,1,0,1,1]
    assert res[-1]['projected_certificates'] == 1
    assert res[-1]['total_prove_s'] == 21
    assert res[-1]['prove_ms_per_request'] == 4200
    assert res[-1]['estimated_verify_ms_per_request'] == 1.6
    with pytest.raises(ValueError):
        list(replay('test', [11], {11:cases[10]}))


def test_published_models_match_the_released_shapes():
    expected = {
        'llama-2-7b': (Model(32,4096,11008,32,32,32000,10000,4096), 6_738_415_616),
        'llama-3-8b': (Model(32,4096,14336,32,8,128256,500000,8192), 8_030_261_248),
        'llama-3-70b': (Model(80,8192,28672,64,8,128256,500000,8192), 70_553_706_496),
        'mistral-large-2407': (Model(88,12288,28672,96,8,32768,1000000,8192), 122_610_069_504),
        'llama-3.1-405b': (Model(126,16384,53248,128,8,128256,500000,8192), 405_853_388_800),
        'ling-1t': (ling.LingModel(80,8192,18432,64,8,157184,600000,8192), 999_705_309_184),
    }
    fixtures_by_name = fixtures() | fixtures(published_large=True) | fixtures(ling=True)
    assert fixtures_by_name.keys() == expected.keys()
    for name, (model, count) in expected.items():
        assert fixtures_by_name[name] == (model, model.lengths)
        compile_fn = ling.compile_program if name == "ling-1t" else compile_program
        programs = set()
        for tokens in model.lengths:
            raw, cost = compile_fn(model, tokens, bytes(32))
            programs.add(raw)
            assert cost['parameters'] == count
            assert cost['logical_macs'] == cost['matmul_macs'] + cost['dense_attention_macs']
            assert cost['tensor_arena_bytes'] >= cost['peak_live_tensor_bytes']
        assert len(programs) == 1


@pytest.fixture
def sample_matrix(tmp_path, monkeypatch):
    """Build temporary inputs with arbitrary unit costs. No prover is required."""
    from benchmarks.llama import amortize
    pins = {'optimized': ('dense', 'ab' * 32), 'ling': ('moe', 'cd' * 32)}
    monkeypatch.setattr(amortize, 'checker_pins', lambda: pins)
    for folder, matrix in [('optimized', fixtures()), ('published', fixtures(published_large=True)),
                           ('ling', fixtures(ling=True))]:
        dest = tmp_path/folder
        dest.mkdir()
        checker = 'ling' if folder == 'ling' else 'optimized'
        relation, image = pins[checker]
        meta = dict(checker=checker, relation=relation, image_id=image, revision=ling.REVISION,
                    backend='test', cpu='fixture', threads=1, r0vm='test', batch=1, mode='prefill',
                    prefix_tokens=0, dtype='bf16', logits='all', repetitions=3,
                    configs={k:asdict(m) for k,(m,_) in matrix.items()})
        (dest/'environment.json').write_text(json.dumps(meta))
        rows = [dict(model=name, tokens=t, repetitions=3, commitment=name, prove_s_median=i)
                for name, (_, lengths) in matrix.items() for i,t in enumerate(lengths, 1)]
        amortize.write_csv(dest/'summary.csv', rows)
    return tmp_path


@pytest.mark.parametrize('bad_field, subset', [('image_id','published'), ('configs','published'),
                                               ('image_id','ling'), ('threads','ling')])
def test_published_comparison_rejects_mixed_inputs(sample_matrix, bad_field, subset):
    from benchmarks.llama.amortize import context_budget
    tmp_path = sample_matrix
    path = tmp_path/subset/'environment.json'
    meta = read_json(path)
    if bad_field == 'configs':
        meta['configs']['llama-3.1-405b']['kv_heads'] = 16
    elif bad_field == 'threads':
        meta['threads'] += 1
    else:
        meta['image_id'] = '00'*32
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        list(context_budget(tmp_path))


def test_budget_adds_individual_costs(sample_matrix):
    from benchmarks.llama.amortize import context_budget
    expected = list(context_budget(sample_matrix))
    assert len(expected) == 12
    for one, four in zip(expected[::2], expected[1::2]):
        assert one['model'] == four['model']
        assert one['certificates'] == 1 and four['certificates'] == 4
        assert one['total_prove_s'] == 1
        assert four['total_prove_s'] == sum(range(1, 5))
        n = four['requests_below_10ms']
        assert four['total_prove_s']*1000/n < 10 <= four['total_prove_s']*1000/(n-1)


@pytest.mark.skipif(not os.environ.get('ZKTEE_TRACE_RUN'), reason='requires a completed replay')
def test_replay_report_reconciles_with_measurements():
    from benchmarks.llama.amortize import read_csv
    folder = Path(os.environ['ZKTEE_TRACE_RUN'])
    statements = read_csv(folder/'statements.csv')
    probed = {int(r['tokens']):float(r['prove_s_median']) for r in read_csv(folder/'summary.csv')}
    assert len(probed) == 31
    assert {int(r['tokens']) for r in statements if r['measured']=='True'} == set(probed)
    trials = read_csv(folder/'client_trials.csv')
    all_rows = read_csv(folder/'replay.csv')
    for name, seq in requests():
        trace = [r for r in all_rows if r['scenario']==name]
        assert [int(r['tokens']) for r in trace] == seq
        end = trace[-1]
        assert int(end['certificates']) == len(set(seq))
        assert int(end['client_verifications']) == len(set((i%10,t) for i,t in enumerate(seq)))
        assert int(end['projected_certificates']) == len(set(seq)-set(probed))
        if name != 'integers':
            assert float(end['total_prove_s']) == pytest.approx(sum(probed[t] for t in set(seq)))
            actual = [r for r in trials if r['scenario']==name]
            assert [r['client_miss'] for r in actual] == [r['client_miss'] for r in trace]
