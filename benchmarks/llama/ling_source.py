"""Cross-check a pinned Ling-1T release without fetching tensor data or importing its code."""

import argparse
import hashlib
import json
from pathlib import Path

from zktee.ir import require
from .ling import LING, REVISION, compile_program

# The upstream Python is inspected as text only.
FILES = {
    "config.json": "c3ee3fe1e54876e6f0a245554504519162fbcd9c3ef92a7bfd6d5ad3b5953721",
    "model.safetensors.index.json": "f4b582640b9c3207db71344eb4d4345e527aaf0426dc3e0b3c97092ec5ca5116",
    "modeling_bailing_moe_v2.py": "2f73b14e5f9f56c5e78df01813bddce43e856ffe4fdcfcd77ec0a3a2111cd1dd",
    "configuration_bailing_moe_v2.py": "84828155191d3644b25f02ad35e0dc781454606b564ba89bb535968645dbc480",
}


def index_names(m):
    yield "model.word_embeddings.weight"
    yield "model.norm.weight"
    yield "lm_head.weight"
    for i in range(m.layers):
        prefix = f"model.layers.{i}."
        for key in ("input_layernorm", "post_attention_layernorm", "attention.query_key_value",
                    "attention.dense", "attention.query_layernorm", "attention.key_layernorm"):
            yield prefix + key + ".weight"
        mlp = prefix + "mlp."
        if i >= m.dense:
            yield mlp + "gate.weight"
            yield mlp + "gate.expert_bias"
            for expert in range(m.experts):
                for proj in ("gate", "up", "down"):
                    yield f"{mlp}experts.{expert}.{proj}_proj.weight"
            mlp += "shared_experts."
        for proj in ("gate", "up", "down"):
            yield mlp + proj + "_proj.weight"


def audit(directory):
    for name, digest in FILES.items():
        require(hashlib.sha256((directory/name).read_bytes()).hexdigest() == digest, f"wrong revision of {name}")
    cfg = json.loads((directory/"config.json").read_text())
    index = json.loads((directory/"model.safetensors.index.json").read_text())
    m = LING
    expected = dict(architectures=["BailingMoeV2ForCausalLM"], num_hidden_layers=m.layers,
                    hidden_size=m.hidden, intermediate_size=m.ffn, first_k_dense_replace=m.dense,
                    moe_intermediate_size=m.expert_ffn, num_attention_heads=m.heads,
                    num_key_value_heads=m.kv_heads, head_dim=m.hidden//m.heads, hidden_act="silu",
                    vocab_size=m.vocab, tie_word_embeddings=False, rope_theta=m.theta, rope_scaling=None,
                    rotary_dim=m.rotary_dim, use_qk_norm=True, use_rmsnorm=True, rms_norm_eps=m.eps,
                    num_experts=m.experts, num_experts_per_tok=m.top_k, num_shared_experts=m.shared,
                    n_group=m.groups, topk_group=m.selected_groups, routed_scaling_factor=m.scale,
                    router_dtype="fp32", score_function="sigmoid", norm_topk_prob=True,
                    moe_router_enable_expert_bias=True, use_qkv_bias=False, use_bias=False,
                    using_split_qkv_in_self_attention=False, torch_dtype="bfloat16")
    require(all(cfg[k] == v for k,v in expected.items()) and cfg["max_position_embeddings"] >= m.max_tokens,
            "model template mismatch")
    names = index["weight_map"]
    require(names.keys() == set(index_names(m)), "unexpected names in weight index")
    _, cost = compile_program(m, 128, bytes(32))
    require(cost["referenced_weight_bytes"] == index["metadata"]["total_size"], "wrong total payload")
    return dict(model="inclusionAI/Ling-1T", revision=REVISION, sha256=FILES,
                checked_config=expected, checked_tensor_names=len(names), shards=len(set(names.values())),
                bf16_parameter_elements=cost["parameters"], fp32_bias_elements=(m.layers-m.dense)*m.experts,
                index_total_bytes=index["metadata"]["total_size"],
                scope="Host metadata comparison only. No tensor content, shard headers or router values read.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with the four pinned metadata and source files")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
