import numpy as np

from microlm.ops import softmax
from microlm.sample import (
    apply_repetition_penalty,
    chat,
    filter_top_k,
    filter_top_p,
    generate,
    next_token_distribution,
)


def test_top_k_keeps_exactly_k_tokens():
    logits = np.array([0.1, 3.0, 2.0, -1.0, 2.5])
    out = filter_top_k(logits, 2)
    kept = np.isfinite(out)
    assert kept.sum() == 2
    assert set(np.where(kept)[0]) == {1, 4}
    np.testing.assert_array_equal(out[kept], logits[kept])


def test_top_k_zero_or_oversized_is_a_no_op():
    logits = np.array([0.1, 3.0, 2.0])
    np.testing.assert_array_equal(filter_top_k(logits, 0), logits)
    np.testing.assert_array_equal(filter_top_k(logits, 10), logits)


def test_top_p_keeps_smallest_set_covering_the_mass():
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    out = filter_top_p(logits, 0.7)
    kept = np.where(np.isfinite(out))[0]
    # 0.5 alone is under 0.7, 0.5 + 0.3 crosses it, so the third token goes.
    assert list(kept) == [0, 1]


def test_top_p_always_keeps_the_top_token():
    logits = np.log(np.array([0.9, 0.1]))
    out = filter_top_p(logits, 0.01)
    assert np.isfinite(out[0]) and not np.isfinite(out[1])


def test_top_p_one_is_a_no_op():
    logits = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(filter_top_p(logits, 1.0), logits)


def test_repetition_penalty_shrinks_seen_logits_towards_zero():
    logits = np.array([2.0, -2.0, 1.0])
    out = apply_repetition_penalty(logits.copy(), [0, 1], 2.0)
    assert out[0] == 1.0     # positive logit divided
    assert out[1] == -4.0    # negative logit multiplied (pushed further down)
    assert out[2] == 1.0     # untouched


def test_distribution_sums_to_one_and_greedy_is_one_hot(tiny_model):
    params, cfg, tok = tiny_model
    ids = tok.encode("hello there")
    probs, raw, attn = next_token_distribution(params, cfg, ids, temperature=0.9, top_p=0.9)
    assert probs.shape == (cfg.vocab_size,)
    assert abs(probs.sum() - 1) < 1e-9
    assert attn is None
    np.testing.assert_allclose(softmax(raw).sum(), 1.0)

    greedy, _, maps = next_token_distribution(params, cfg, ids, temperature=0, capture_attn=True)
    assert greedy.max() == 1.0 and (greedy > 0).sum() == 1
    assert int(np.argmax(greedy)) == int(np.argmax(raw))
    assert len(maps) == cfg.n_layer
    assert maps[0].shape == (1, cfg.n_head, len(ids), len(ids))


def test_generate_respects_the_budget_and_is_seeded(tiny_model):
    params, cfg, tok = tiny_model
    prompt = [tok.user_id] + tok.encode("hello") + [tok.end_id, tok.bot_id]
    a = generate(params, cfg, tok, prompt, max_new_tokens=5, rng=np.random.default_rng(3))
    b = generate(params, cfg, tok, prompt, max_new_tokens=5, rng=np.random.default_rng(3))
    assert a == b
    assert len(a) <= 5
    assert all(0 <= t < cfg.vocab_size for t in a)
    assert tok.end_id not in a


def test_chat_returns_text(tiny_model):
    params, cfg, tok = tiny_model
    reply = chat(params, cfg, tok, [("user", "hello")], max_new_tokens=4,
                 rng=np.random.default_rng(0))
    assert isinstance(reply, str)
