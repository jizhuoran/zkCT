def mlp(x, layer):
    gate = silu(x @ layer["gate"])
    up = x @ layer["up"]
    return (gate * up) @ layer["down"]


def forward(tokens):
    x = embedding(tokens, weights["embedding"])
    for i in range(config.num_layers):
        layer = weights["layers"][i]
        n = rms_norm(x, layer["attn_norm"])
        q = n @ layer["q"]
        k = n @ layer["k"]
        v = n @ layer["v"]
        q = rope(q, theta=config.theta)
        k = rope(k, theta=config.theta)
        a = causal_attention(q, k, v, heads=config.num_heads, kv_heads=config.num_kv_heads)
        x = x + a @ layer["o"]
        x = x + mlp(rms_norm(x, layer["mlp_norm"]), layer)
    return rms_norm(x, weights["final_norm"]) @ weights["lm_head"]
