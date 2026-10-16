"""Numerical gradient check.

Every gradient in model.py is written by hand, so the only way to trust it is
to compare against central finite differences. Run: python -m tests.test_grad
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microlm.model import (  # noqa: E402
    Config,
    Controls,
    backward,
    forward,
    init_params,
    param_count,
)
from microlm.ops import cross_entropy  # noqa: E402


def compute_loss(params, x, y, cfg, controls):
    logits, _ = forward(params, x, cfg, controls=controls)
    loss, _ = cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    return loss


def analytic_grads(params, x, y, cfg, controls):
    logits, cache = forward(params, x, cfg, controls=controls)
    v = logits.shape[-1]
    _, dlogits = cross_entropy(logits.reshape(-1, v), y.reshape(-1))
    return backward(dlogits.reshape(logits.shape), params, cache, cfg)


# A central difference carries two competing errors: O(eps^2) truncation and
# O(machine_eps / eps) roundoff. The step that balances them differs per
# parameter, so each entry is measured at several steps and scored on its best
# one. A correct gradient matches closely at *some* step; a wrong one matches
# at none.
EPS_SWEEP = (1e-6, 1e-5, 1e-4)


def check(name, params, grads, x, y, cfg, controls, rng, n_samples=16):
    """Poke random entries of one tensor and compare the two gradients."""
    flat = params[name].reshape(-1)
    exact_flat = grads[name].reshape(-1)
    picks = rng.choice(flat.size, size=min(n_samples, flat.size), replace=False)

    worst_rel, worst_abs = 0.0, 0.0
    for p in picks:
        original = flat[p]
        exact = exact_flat[p]

        best_rel, best_abs = np.inf, np.inf
        for eps in EPS_SWEEP:
            flat[p] = original + eps
            plus = compute_loss(params, x, y, cfg, controls)
            flat[p] = original - eps
            minus = compute_loss(params, x, y, cfg, controls)
            flat[p] = original

            numeric = (plus - minus) / (2 * eps)
            diff = abs(numeric - exact)
            rel = diff / max(abs(numeric), abs(exact), 1e-12)
            if rel < best_rel:
                best_rel, best_abs = rel, diff

        worst_rel = max(worst_rel, best_rel)
        worst_abs = max(worst_abs, best_abs)

    return worst_rel, worst_abs


def main():
    rng = np.random.default_rng(7)
    cfg = Config(vocab_size=23, n_layer=2, n_head=2, d_model=8, block_size=6, d_ff_mult=2)

    params = init_params(cfg, seed=3)
    # Randomise LayerNorm gains/biases so their gradients are actually exercised.
    for k, v in params.items():
        if k.endswith("_g") or k.endswith("_b") or k.endswith("_qkv") or k.endswith("_fc"):
            params[k] = v + rng.normal(0, 0.1, v.shape)

    x = rng.integers(0, cfg.vocab_size, size=(3, cfg.block_size))
    y = rng.integers(0, cfg.vocab_size, size=(3, cfg.block_size))

    # Non-neutral controls, so the gain paths are checked too.
    controls = Controls(
        head_gain=rng.uniform(0.5, 1.5, (cfg.n_layer, cfg.n_head)),
        attn_gain=rng.uniform(0.5, 1.5, cfg.n_layer),
        mlp_gain=rng.uniform(0.5, 1.5, cfg.n_layer),
    )

    grads = analytic_grads(params, x, y, cfg, controls)

    tol = 1e-5
    failures = []
    print(f"{'tensor':<16} {'shape':<14} {'rel err':>10} {'abs err':>10}")
    print("-" * 54)
    for name in sorted(params):
        rel, abs_err = check(name, params, grads, x, y, cfg, controls, rng)
        ok = rel < tol
        if not ok:
            failures.append((name, rel))
        print(
            f"{name:<16} {str(params[name].shape):<14} "
            f"{rel:>10.2e} {abs_err:>10.2e}  {'ok' if ok else 'FAIL'}"
        )

    print("-" * 54)
    print(f"{param_count(params):,} params checked across {len(params)} tensors")
    if failures:
        print(f"FAILED: {len(failures)} tensor(s) exceeded {tol:g} relative error")
        for name, rel in failures:
            print(f"  {name}: {rel:.3e}")
        return 1

    print(f"All gradients match finite differences (rel err < {tol:g}).")
    return 0


def test_gradients_match_finite_differences():
    # Same check, run by pytest. The table still prints under -s.
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
