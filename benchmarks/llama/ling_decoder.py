def projected_attention(x, layer):
    n = rms_norm(x, layer["attn_norm"], eps=config.eps)
    q = n @ layer["q"]
    k = n @ layer["k"]
    v = n @ layer["v"]
    q = head_norm(q, layer["q_norm"], eps=config.eps)
    k = head_norm(k, layer["k_norm"], eps=config.eps)
    q = rope(q, theta=config.theta, rotary_dim=config.rotary_dim)
    k = rope(k, theta=config.theta, rotary_dim=config.rotary_dim)
    a = causal_attention(q, k, v, heads=config.num_heads, kv_heads=config.num_kv_heads)
    return x + a @ layer["o"]


def mlp(x, layer):
    return (silu(x @ layer["gate"]) * (x @ layer["up"])) @ layer["down"]


def moe(x, layer):
    logits = router_linear(x, layer["router"])
    route = grouped_topk(logits, layer["bias"], k=config.top_k, groups=config.groups,
                         selected_groups=config.selected_groups, scale=config.scale)
    gate = silu(expert_expand(x, route, layer["expert_gate"]))
    up = expert_expand(x, route, layer["expert_up"])
    out = expert_contract(gate * up, route, layer["expert_down"])
    return weighted_sum(out, route) + mlp(x, layer)


def forward(tokens):
    x = embedding(tokens, weights["embedding"])
    for i in range(config.dense):
        layer = weights["layers"][i]
        x = projected_attention(x, layer)
        x = x + mlp(rms_norm(x, layer["mlp_norm"], eps=config.eps), layer)
    for i in range(config.dense, config.num_layers):
        layer = weights["layers"][i]
        x = projected_attention(x, layer)
        x = x + moe(rms_norm(x, layer["mlp_norm"], eps=config.eps), layer)
    return rms_norm(x, weights["final_norm"], eps=config.eps) @ weights["lm_head"]
