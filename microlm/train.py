"""Trains the model. AdamW, cosine schedule with warmup, gradient clipping.

Run: python -m microlm.train
"""

import argparse
import math
import os
import time

import numpy as np

from .model import Config, init_params, loss_and_grads, forward, param_count, save
from .ops import cross_entropy
from .corpus import load_conversations, build_tokenizer, encode_stream, split_stream, get_batch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data", "chitchat.jsonl")
CKPT_DIR = os.path.join(HERE, "checkpoints")


class AdamW:
    """Adam with decoupled weight decay. Biases and LayerNorm gains are exempt."""

    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        # Only decay matrices - decaying a LayerNorm gain toward zero is harmful.
        self.decay = {k: (arr.ndim >= 2) for k, arr in params.items()}

    def step(self, params, grads, lr):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t

        for k, p in params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)

            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2

            if self.wd and self.decay[k]:
                p -= lr * self.wd * p
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grads(grads, max_norm):
    total = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for g in grads.values():
            g *= scale
    return total


def lr_at(step, total, base_lr, warmup, min_frac=0.1):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return base_lr * (min_frac + (1 - min_frac) * cosine)


@np.errstate(all="ignore")
def evaluate(params, stream, cfg, rng, batches=12, batch_size=32):
    losses = []
    for _ in range(batches):
        x, y = get_batch(stream, batch_size, cfg.block_size, rng)
        logits, _ = forward(params, x, cfg)
        loss, _ = cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        losses.append(loss)
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser(description="Train microlm")
    # Validation loss bottoms out around 2200-2500 steps on the default
    # corpus and climbs after that, so this is where the run is stopped.
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default=os.path.join(CKPT_DIR, "model.npz"))
    args = ap.parse_args()

    if not os.path.exists(DATA):
        raise SystemExit("corpus missing - run: python data/build_corpus.py")

    conversations = load_conversations(DATA)
    tok = build_tokenizer(conversations)
    stream = encode_stream(conversations, tok)
    train_stream, val_stream = split_stream(stream)

    cfg = Config(
        vocab_size=len(tok),
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        block_size=args.block_size,
    )

    rng = np.random.default_rng(args.seed)
    params = init_params(cfg, seed=args.seed)
    opt = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(CKPT_DIR, exist_ok=True)
    tok.save(os.path.join(CKPT_DIR, "tokenizer.json"))

    print(f"vocab {len(tok)}  params {param_count(params):,}  "
          f"train tokens {len(train_stream):,}  val tokens {len(val_stream):,}")
    print(f"{cfg.n_layer} layers x {cfg.n_head} heads x d{cfg.d_model}, "
          f"context {cfg.block_size}\n")
    print(f"{'step':>6} {'lr':>9} {'train':>8} {'val':>8} {'gnorm':>8} {'elapsed':>9}")
    print("-" * 54)

    history = []
    best_val = float("inf")
    start = time.perf_counter()

    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        x, y = get_batch(train_stream, args.batch_size, cfg.block_size, rng)
        loss, grads = loss_and_grads(params, x, y, cfg)
        gnorm = clip_grads(grads, args.clip)
        opt.step(params, grads, lr)

        if step % args.eval_every == 0 or step == args.steps - 1:
            val = evaluate(params, val_stream, cfg, np.random.default_rng(0))
            elapsed = time.perf_counter() - start
            print(f"{step:>6} {lr:>9.2e} {loss:>8.4f} {val:>8.4f} "
                  f"{gnorm:>8.3f} {elapsed:>8.1f}s")
            history.append({"step": step, "train": float(loss), "val": val})
            if val < best_val:
                best_val = val
                save(args.out, params, cfg)

    print("-" * 54)
    total = time.perf_counter() - start
    print(f"done in {total/60:.1f} min - best val loss {best_val:.4f} "
          f"(perplexity {math.exp(best_val):.2f})")
    print(f"checkpoint -> {args.out}")

    import json
    with open(os.path.join(CKPT_DIR, "history.json"), "w") as f:
        json.dump({"history": history, "best_val": best_val}, f, indent=2)


if __name__ == "__main__":
    main()
