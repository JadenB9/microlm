"""A small decoder-only transformer, forward and backward written by hand.

Layout per block: pre-LayerNorm, causal multi-head attention, pre-LayerNorm,
GELU MLP. The output head shares weights with the token embedding.

`Controls` lets the wrapper scale individual attention heads and whole branches
at inference time without retraining - that is what the weight inspector drives.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np

from .ops import (
    cross_entropy,
    gelu_backward,
    gelu_forward,
    layernorm_backward,
    layernorm_forward,
    linear_backward,
    linear_forward,
    softmax,
    softmax_backward,
)


@dataclass
class Config:
    vocab_size: int = 512
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    block_size: int = 64
    d_ff_mult: int = 4

    @property
    def head_dim(self):
        return self.d_model // self.n_head

    @property
    def d_ff(self):
        return self.d_model * self.d_ff_mult


@dataclass
class Controls:
    """Inference-time knobs. All default to 1.0 (a no-op)."""

    head_gain: np.ndarray = None   # (n_layer, n_head)
    attn_gain: np.ndarray = None   # (n_layer,)
    mlp_gain: np.ndarray = None    # (n_layer,)

    @classmethod
    def neutral(cls, cfg):
        return cls(
            head_gain=np.ones((cfg.n_layer, cfg.n_head)),
            attn_gain=np.ones(cfg.n_layer),
            mlp_gain=np.ones(cfg.n_layer),
        )


def block_key(i, name):
    return f"b{i}.{name}"


def init_params(cfg, seed=0):
    """Scaled init: 0.02 std, with residual projections shrunk by depth."""
    rng = np.random.default_rng(seed)
    p = {}

    p["tok_emb"] = rng.normal(0, 0.02, (cfg.vocab_size, cfg.d_model))
    p["pos_emb"] = rng.normal(0, 0.02, (cfg.block_size, cfg.d_model))

    resid_std = 0.02 / np.sqrt(2 * cfg.n_layer)
    for i in range(cfg.n_layer):
        p[block_key(i, "ln1_g")] = np.ones(cfg.d_model)
        p[block_key(i, "ln1_b")] = np.zeros(cfg.d_model)
        p[block_key(i, "w_qkv")] = rng.normal(0, 0.02, (cfg.d_model, 3 * cfg.d_model))
        p[block_key(i, "b_qkv")] = np.zeros(3 * cfg.d_model)
        p[block_key(i, "w_proj")] = rng.normal(0, resid_std, (cfg.d_model, cfg.d_model))
        p[block_key(i, "b_proj")] = np.zeros(cfg.d_model)

        p[block_key(i, "ln2_g")] = np.ones(cfg.d_model)
        p[block_key(i, "ln2_b")] = np.zeros(cfg.d_model)
        p[block_key(i, "w_fc")] = rng.normal(0, 0.02, (cfg.d_model, cfg.d_ff))
        p[block_key(i, "b_fc")] = np.zeros(cfg.d_ff)
        p[block_key(i, "w_out")] = rng.normal(0, resid_std, (cfg.d_ff, cfg.d_model))
        p[block_key(i, "b_out")] = np.zeros(cfg.d_model)

    p["lnf_g"] = np.ones(cfg.d_model)
    p["lnf_b"] = np.zeros(cfg.d_model)
    return p


def param_count(params):
    return sum(int(v.size) for v in params.values())


def _causal_mask(t):
    return np.tril(np.ones((t, t), dtype=bool))


def _attention_forward(x, p, i, cfg, head_gain, capture):
    """x: (B, T, D) -> (B, T, D). Returns (out, cache, attn_probs_or_None)."""
    b, t, d = x.shape
    h, hd = cfg.n_head, cfg.head_dim

    qkv, lin_cache = linear_forward(x, p[block_key(i, "w_qkv")], p[block_key(i, "b_qkv")])
    q, k, v = np.split(qkv, 3, axis=-1)

    # (B, T, D) -> (B, H, T, hd)
    def to_heads(z):
        return z.reshape(b, t, h, hd).transpose(0, 2, 1, 3)

    q, k, v = to_heads(q), to_heads(k), to_heads(v)

    scale = 1.0 / np.sqrt(hd)
    att = (q @ k.transpose(0, 1, 3, 2)) * scale
    mask = _causal_mask(t)
    att = np.where(mask, att, -np.inf)
    probs = softmax(att, axis=-1)

    y = probs @ v                                    # (B, H, T, hd)
    y = y * head_gain[i].reshape(1, h, 1, 1)         # per-head volume knob
    y_merged = y.transpose(0, 2, 1, 3).reshape(b, t, d)

    out, proj_cache = linear_forward(
        y_merged, p[block_key(i, "w_proj")], p[block_key(i, "b_proj")]
    )
    cache = (lin_cache, proj_cache, q, k, v, probs, mask, scale, head_gain[i], (b, t, d))
    return out, cache, (probs if capture else None)


def _attention_backward(dout, cache, i, cfg, grads):
    lin_cache, proj_cache, q, k, v, probs, mask, scale, gain, (b, t, d) = cache
    h, hd = cfg.n_head, cfg.head_dim

    dy_merged, dw_proj, db_proj = linear_backward(dout, proj_cache)
    grads[block_key(i, "w_proj")] += dw_proj
    grads[block_key(i, "b_proj")] += db_proj

    dy = dy_merged.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
    dy = dy * gain.reshape(1, h, 1, 1)

    dprobs = dy @ v.transpose(0, 1, 3, 2)
    dv = probs.transpose(0, 1, 3, 2) @ dy

    datt = softmax_backward(dprobs, probs, axis=-1)
    datt = np.where(mask, datt, 0.0)

    dq = (datt @ k) * scale
    dk = (datt.transpose(0, 1, 3, 2) @ q) * scale

    def from_heads(z):
        return z.transpose(0, 2, 1, 3).reshape(b, t, d)

    dqkv = np.concatenate([from_heads(dq), from_heads(dk), from_heads(dv)], axis=-1)
    dx, dw_qkv, db_qkv = linear_backward(dqkv, lin_cache)
    grads[block_key(i, "w_qkv")] += dw_qkv
    grads[block_key(i, "b_qkv")] += db_qkv
    return dx


def forward(params, idx, cfg, controls=None, capture_attn=False):
    """idx: (B, T) int array of token ids. Returns (logits, cache)."""
    b, t = idx.shape
    if t > cfg.block_size:
        raise ValueError(f"sequence of {t} exceeds block size {cfg.block_size}")

    ctrl = controls or Controls.neutral(cfg)
    head_gain = ctrl.head_gain
    attn_gain = ctrl.attn_gain
    mlp_gain = ctrl.mlp_gain

    x = params["tok_emb"][idx] + params["pos_emb"][:t]

    block_caches = []
    attn_maps = []
    for i in range(cfg.n_layer):
        h1, ln1_cache = layernorm_forward(
            x, params[block_key(i, "ln1_g")], params[block_key(i, "ln1_b")]
        )
        a, attn_cache, probs = _attention_forward(h1, params, i, cfg, head_gain, capture_attn)
        x = x + attn_gain[i] * a
        if capture_attn:
            attn_maps.append(probs)

        h2, ln2_cache = layernorm_forward(
            x, params[block_key(i, "ln2_g")], params[block_key(i, "ln2_b")]
        )
        fc, fc_cache = linear_forward(h2, params[block_key(i, "w_fc")], params[block_key(i, "b_fc")])
        act, gelu_cache = gelu_forward(fc)
        m, out_cache = linear_forward(
            act, params[block_key(i, "w_out")], params[block_key(i, "b_out")]
        )
        x = x + mlp_gain[i] * m

        block_caches.append((ln1_cache, attn_cache, ln2_cache, fc_cache, gelu_cache, out_cache))

    xf, lnf_cache = layernorm_forward(x, params["lnf_g"], params["lnf_b"])
    logits = xf @ params["tok_emb"].T          # weight tying

    cache = {
        "idx": idx,
        "blocks": block_caches,
        "lnf": lnf_cache,
        "xf": xf,
        "shape": (b, t),
        "attn_gain": attn_gain,
        "mlp_gain": mlp_gain,
        "attn_maps": attn_maps if capture_attn else None,
    }
    return logits, cache


def backward(dlogits, params, cache, cfg):
    """dlogits: (B, T, V). Returns a dict of gradients matching `params`."""
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    b, t = cache["shape"]
    xf = cache["xf"]

    # logits = xf @ tok_emb.T - gradient flows to both operands.
    dxf = dlogits @ params["tok_emb"]
    grads["tok_emb"] += (
        dlogits.reshape(-1, dlogits.shape[-1]).T @ xf.reshape(-1, cfg.d_model)
    )

    dx, dg, db = layernorm_backward(dxf, cache["lnf"])
    grads["lnf_g"] += dg
    grads["lnf_b"] += db

    for i in reversed(range(cfg.n_layer)):
        ln1_cache, attn_cache, ln2_cache, fc_cache, gelu_cache, out_cache = cache["blocks"][i]

        # --- MLP branch ---
        dm = dx * cache["mlp_gain"][i]
        dact, dw_out, db_out = linear_backward(dm, out_cache)
        grads[block_key(i, "w_out")] += dw_out
        grads[block_key(i, "b_out")] += db_out

        dfc = gelu_backward(dact, gelu_cache)
        dh2, dw_fc, db_fc = linear_backward(dfc, fc_cache)
        grads[block_key(i, "w_fc")] += dw_fc
        grads[block_key(i, "b_fc")] += db_fc

        dln2, dg2, db2 = layernorm_backward(dh2, ln2_cache)
        grads[block_key(i, "ln2_g")] += dg2
        grads[block_key(i, "ln2_b")] += db2
        dx = dx + dln2                       # residual add

        # --- Attention branch ---
        da = dx * cache["attn_gain"][i]
        dh1 = _attention_backward(da, attn_cache, i, cfg, grads)

        dln1, dg1, db1 = layernorm_backward(dh1, ln1_cache)
        grads[block_key(i, "ln1_g")] += dg1
        grads[block_key(i, "ln1_b")] += db1
        dx = dx + dln1                       # residual add

    # --- Embeddings ---
    idx = cache["idx"]
    np.add.at(grads["tok_emb"], idx.reshape(-1), dx.reshape(-1, cfg.d_model))
    grads["pos_emb"][:t] += dx.sum(axis=0)
    return grads


def loss_and_grads(params, x, y, cfg, ignore_index=-1):
    """One training step's worth of work: forward, loss, backward."""
    logits, cache = forward(params, x, cfg)
    v = logits.shape[-1]
    loss, dlogits_flat = cross_entropy(
        logits.reshape(-1, v), y.reshape(-1), ignore_index=ignore_index
    )
    grads = backward(dlogits_flat.reshape(logits.shape), params, cache, cfg)
    return loss, grads


def save(path, params, cfg):
    np.savez_compressed(path, __config__=np.frombuffer(
        json.dumps(asdict(cfg)).encode(), dtype=np.uint8
    ), **params)


def load(path):
    data = np.load(path, allow_pickle=False)
    params = {k: data[k] for k in data.files if k != "__config__"}
    cfg = Config(**json.loads(data["__config__"].tobytes().decode()))
    return params, cfg
