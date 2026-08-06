"""Forward and backward passes for every primitive the model needs.

Everything here is plain NumPy. Each forward returns (output, cache) and the
matching backward takes (grad_out, cache) and returns the input gradients.
No autograd, no framework - the chain rule is written out by hand so you can
read exactly what happens to every weight.
"""

import numpy as np


def linear_forward(x, w, b):
    """x: (..., in), w: (in, out), b: (out,) -> (..., out)"""
    return x @ w + b, (x, w)


def linear_backward(dout, cache):
    x, w = cache
    # Flatten every leading dimension so this works for (B, T, D) and (N, D).
    x_flat = x.reshape(-1, x.shape[-1])
    dout_flat = dout.reshape(-1, dout.shape[-1])

    dx = (dout_flat @ w.T).reshape(x.shape)
    dw = x_flat.T @ dout_flat
    db = dout_flat.sum(axis=0)
    return dx, dw, db


def layernorm_forward(x, gamma, beta, eps=1e-5):
    """Normalise over the last axis, then scale and shift."""
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = xc * inv_std
    return gamma * xhat + beta, (xhat, inv_std, gamma)


def layernorm_backward(dout, cache):
    xhat, inv_std, gamma = cache
    d = xhat.shape[-1]

    dgamma = (dout * xhat).reshape(-1, d).sum(axis=0)
    dbeta = dout.reshape(-1, d).sum(axis=0)

    dxhat = dout * gamma
    # Both correction terms come from mu and var depending on every element.
    mean_dxhat = dxhat.mean(axis=-1, keepdims=True)
    mean_dxhat_xhat = (dxhat * xhat).mean(axis=-1, keepdims=True)
    dx = inv_std * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat)
    return dx, dgamma, dbeta


# tanh approximation of GELU - the same one GPT-2 uses.
_GELU_C = np.sqrt(2.0 / np.pi)


def gelu_forward(x):
    inner = _GELU_C * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    return 0.5 * x * (1.0 + t), (x, t)


def gelu_backward(dout, cache):
    x, t = cache
    dinner = _GELU_C * (1.0 + 3 * 0.044715 * x ** 2)
    dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dinner
    return dout * dx


def softmax(x, axis=-1):
    """Numerically stable softmax."""
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def softmax_backward(dout, probs, axis=-1):
    """Jacobian-vector product for softmax, without building the Jacobian."""
    dot = (dout * probs).sum(axis=axis, keepdims=True)
    return probs * (dout - dot)


def cross_entropy(logits, targets, ignore_index=-1):
    """Mean cross entropy over all non-ignored positions.

    logits: (N, V) float, targets: (N,) int. Returns (loss, dlogits).
    """
    n = logits.shape[0]
    keep = targets != ignore_index
    n_keep = max(int(keep.sum()), 1)

    probs = softmax(logits, axis=-1)
    safe_targets = np.where(keep, targets, 0)
    picked = probs[np.arange(n), safe_targets]
    loss = -np.log(np.maximum(picked[keep], 1e-12)).sum() / n_keep

    dlogits = probs.copy()
    dlogits[np.arange(n), safe_targets] -= 1.0
    dlogits[~keep] = 0.0
    dlogits /= n_keep
    return loss, dlogits
