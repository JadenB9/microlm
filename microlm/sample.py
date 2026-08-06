"""Text generation and the decoding knobs the wrapper exposes."""

import numpy as np

from .model import forward
from .ops import softmax


def apply_repetition_penalty(logits, generated, penalty):
    """Divide the logit of any already-generated token (CTRL-style penalty)."""
    if penalty == 1.0 or not generated:
        return logits
    for tok in set(generated):
        if logits[tok] > 0:
            logits[tok] /= penalty
        else:
            logits[tok] *= penalty
    return logits


def filter_top_k(logits, k):
    if not k or k <= 0 or k >= logits.size:
        return logits
    cutoff = np.partition(logits, -k)[-k]
    return np.where(logits < cutoff, -np.inf, logits)


def filter_top_p(logits, p):
    """Nucleus filtering: keep the smallest set of tokens covering mass p."""
    if p is None or p >= 1.0 or p <= 0.0:
        return logits
    order = np.argsort(logits)[::-1]
    probs = softmax(logits[order])
    cumulative = np.cumsum(probs)

    # Always keep the top token, then everything up to the point we cross p.
    keep = cumulative - probs < p
    keep[0] = True

    out = np.full_like(logits, -np.inf)
    out[order[keep]] = logits[order[keep]]
    return out


def next_token_distribution(params, cfg, ids, controls=None, temperature=1.0,
                            top_k=0, top_p=1.0, repetition_penalty=1.0,
                            capture_attn=False):
    """Run the model on `ids` and return (probs, raw_logits, attn_maps)."""
    window = ids[-cfg.block_size:]
    x = np.array([window], dtype=np.int64)
    logits, cache = forward(params, x, cfg, controls=controls, capture_attn=capture_attn)

    raw = logits[0, -1].astype(np.float64)
    work = raw.copy()
    work = apply_repetition_penalty(work, window, repetition_penalty)

    if temperature <= 0:
        # Greedy: collapse onto the argmax.
        probs = np.zeros_like(work)
        probs[int(np.argmax(work))] = 1.0
        return probs, raw, cache["attn_maps"]

    work = work / temperature
    work = filter_top_k(work, top_k)
    work = filter_top_p(work, top_p)
    return softmax(work), raw, cache["attn_maps"]


def generate(params, cfg, tok, prompt_ids, max_new_tokens=32, controls=None,
             temperature=0.8, top_k=0, top_p=0.95, repetition_penalty=1.1,
             stop_ids=None, rng=None):
    """Sample tokens until `stop_ids` or the budget runs out."""
    rng = rng or np.random.default_rng()
    stop_ids = set(stop_ids or [tok.end_id])

    ids = list(prompt_ids)
    produced = []
    for _ in range(max_new_tokens):
        probs, _, _ = next_token_distribution(
            params, cfg, ids, controls=controls, temperature=temperature,
            top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
        )
        nxt = int(rng.choice(len(probs), p=probs))
        if nxt in stop_ids:
            break
        ids.append(nxt)
        produced.append(nxt)
    return produced


def chat(params, cfg, tok, history, **kwargs):
    """history: list of (role, text). Returns the model's next bot reply."""
    ids = []
    for role, text in history:
        marker = tok.user_id if role == "user" else tok.bot_id
        ids.extend([marker] + tok.encode(text) + [tok.end_id])
    ids.append(tok.bot_id)

    produced = generate(params, cfg, tok, ids, **kwargs)
    return tok.decode(produced)
