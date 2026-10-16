"""Shared fixtures: a throwaway model small enough that every test is instant."""

import numpy as np
import pytest

from microlm.model import Config, init_params, save
from microlm.tokenizer import Tokenizer

TEXTS = [
    "hello there",
    "how are you",
    "i am fine, thanks. what about you?",
    "what is your name",
    "i'm micro (a very small model)",
    "bye for now",
]


@pytest.fixture(scope="session")
def tiny_paths(tmp_path_factory):
    """Write a random 2-layer model + tokenizer to disk, like a real checkpoint."""
    d = tmp_path_factory.mktemp("ckpt")
    tok = Tokenizer.build(TEXTS)
    cfg = Config(vocab_size=len(tok), n_layer=2, n_head=2, d_model=8, block_size=8, d_ff_mult=2)
    params = init_params(cfg, seed=1)
    save(str(d / "model.npz"), params, cfg)
    tok.save(str(d / "tokenizer.json"))
    return str(d / "model.npz"), str(d / "tokenizer.json")


@pytest.fixture
def tiny_model():
    tok = Tokenizer.build(TEXTS)
    cfg = Config(vocab_size=len(tok), n_layer=2, n_head=2, d_model=8, block_size=8, d_ff_mult=2)
    return init_params(cfg, seed=1), cfg, tok


@pytest.fixture
def rng():
    return np.random.default_rng(0)
