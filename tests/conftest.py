"""Shared fixtures: a tiny randomly initialised GPT, a byte tokenizer and small task sets.

Nothing here needs the sibling checkpoint, Ollama or the network.
"""

from pathlib import Path

import pytest
import torch

from weightedit.corrupt import Corruption
from weightedit.experiment import Context
from weightedit.gpt import GPT, ModelConfig
from weightedit.synth import generate_examples
from weightedit.tasks import EncodedSet, encode_set
from weightedit.tokenizer import BPETokenizer

torch.set_num_threads(2)


@pytest.fixture
def tokenizer() -> BPETokenizer:
    return BPETokenizer([])


@pytest.fixture
def tiny_model(tokenizer: BPETokenizer) -> GPT:
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=3, n_head=2, d_model=16)
    model = GPT(config)
    model.eval()
    return model


@pytest.fixture
def practice(tokenizer: BPETokenizer) -> EncodedSet:
    return encode_set(tokenizer, generate_examples(8, seed=1, answer_rate=0.0))


@pytest.fixture
def heldout(tokenizer: BPETokenizer) -> EncodedSet:
    return encode_set(tokenizer, generate_examples(12, seed=2, answer_rate=0.0))


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    return tmp_path / "scratch"


@pytest.fixture
def context(
    tokenizer: BPETokenizer,
    tiny_model: GPT,
    practice: EncodedSet,
    heldout: EncodedSet,
    scratch: Path,
) -> Context:
    suite = [
        Corruption("scale-0", "scale", "blocks.1.mlp.fc", None, 10.0, 0),
        Corruption("swap-0", "swap", "blocks.0.attn.proj", "blocks.2.attn.proj", 1.0, 0),
    ]
    return Context(tokenizer, practice, heldout, tiny_model, tiny_model, suite, scratch)
