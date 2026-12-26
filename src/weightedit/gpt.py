"""The 3.4M-parameter GPT from the sibling repository, reduced to what this study needs.

Copied from `pytorch-gpt-tool-calling` (same author, MIT): configuration, RMSNorm,
rotary embeddings, attention and the GPT module, without the key-value cache,
because every measurement here is one teacher-forced forward pass. Parameter names
match the sibling's checkpoints so its files load unchanged.
"""

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

IGNORE_INDEX = -100


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    mlp_ratio: int = 4
    dropout: float = 0.0
    pos: str = "rotary"
    norm: str = "rmsnorm"
    tie_weights: bool = True
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.pos != "rotary" or self.norm != "rmsnorm":
            raise ValueError("this copy supports only rotary positions with RMSNorm")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("rotary embeddings need an even head dimension")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).type_as(x) * self.weight


def rope_tables(head_dim: int, max_positions: int, base: float) -> tuple[Tensor, Tensor]:
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    inverse_frequency = 1.0 / (base**exponents)
    angles = torch.outer(torch.arange(max_positions, dtype=torch.float32), inverse_frequency)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        cos, sin = rope_tables(self.head_dim, config.block_size, config.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.causal_mask: Tensor
        self.rope_cos: Tensor
        self.rope_sin: Tensor

    def forward(self, x: Tensor) -> Tensor:
        batch, steps, channels = x.shape
        q, k, v = (
            part.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        cos, sin = self.rope_cos[:steps], self.rope_sin[:steps]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:steps, :steps], float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(batch, steps, channels)
        result: Tensor = self.proj(out)
        return result


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.mlp_ratio * config.d_model
        self.fc = nn.Linear(config.d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.proj(F.gelu(self.fc(x)))
        return out


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the new residual stream and the two sub-layer outputs (for probes)."""
        attended = self.attn(self.norm1(x))
        x = x + attended
        mixed = self.mlp(self.norm2(x))
        return x + mixed, attended, mixed


class GPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            assert isinstance(block, Block)
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_with_probes(self, idx: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Logits plus, per layer, the attention output, MLP output and residual stream."""
        if idx.shape[1] > self.config.block_size:
            raise ValueError("sequence exceeds block_size")
        x = self.tok_emb(idx)
        probes: list[Tensor] = []
        for block in self.blocks:
            x, attended, mixed = block(x)
            probes.extend((attended, mixed, x))
        logits: Tensor = self.lm_head(self.norm_f(x))
        return logits, probes

    def forward(self, idx: Tensor) -> Tensor:
        return self.forward_with_probes(idx)[0]


def load_model(path: Path) -> GPT:
    """Rebuild a GPT from a sibling checkpoint (or one written by `save_model`)."""
    # weights_only keeps unpickling to tensors and plain containers.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("model_config") is None:
        raise ValueError(f"{path} does not contain a model configuration")
    model = GPT(ModelConfig.from_dict(payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model


def save_model(model: GPT, path: Path) -> None:
    """Write weights in the sibling's checkpoint layout, so either repository can read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "step": 0,
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": None,
        "scaler_state": None,
        "sampler_state": None,
        "torch_rng_state": None,
        "model_config": model.config.to_dict(),
        "train_config": None,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
