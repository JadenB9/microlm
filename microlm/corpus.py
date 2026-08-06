"""Turns the conversation jsonl into a flat stream of token ids.

Each turn becomes `<user> ... <end>` or `<bot> ... <end>`, conversations are
concatenated, and training samples are random windows of that stream. The role
markers are what teach the model to stop talking at the end of a reply.
"""

import json

import numpy as np

from .tokenizer import Tokenizer


def load_conversations(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_tokenizer(conversations, min_count=1):
    texts = [t["text"] for c in conversations for t in c["turns"]]
    return Tokenizer.build(texts, min_count=min_count)


def encode_turn(tok, role, text):
    marker = tok.user_id if role == "user" else tok.bot_id
    return [marker] + tok.encode(text) + [tok.end_id]


def encode_stream(conversations, tok):
    ids = []
    for conv in conversations:
        for turn in conv["turns"]:
            ids.extend(encode_turn(tok, turn["role"], turn["text"]))
    return np.array(ids, dtype=np.int32)


def split_stream(stream, val_frac=0.05):
    n_val = int(len(stream) * val_frac)
    return stream[:-n_val], stream[-n_val:]


def get_batch(stream, batch_size, block_size, rng):
    """Random contiguous windows; y is x shifted by one."""
    hi = len(stream) - block_size - 1
    starts = rng.integers(0, hi, size=batch_size)
    x = np.stack([stream[s : s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([stream[s + 1 : s + 1 + block_size] for s in starts]).astype(np.int64)
    return x, y
