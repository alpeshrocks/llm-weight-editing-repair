"""The gradient upper reference: ordinary fine-tuning on the practice set.

It sees exactly what the other editors see (the 64 graded practice problems) but may
change every weight using gradients. It is a reference point for how much of the
damage is recoverable from that little data, not a competitor in the no-gradient game.
"""

import torch
from torch.nn import functional as F

from weightedit.gpt import GPT
from weightedit.tasks import EncodedSet

STEPS = 100
LEARNING_RATE = 1e-3


def finetune(model: GPT, practice: EncodedSet, steps: int = STEPS, seed: int = 0) -> list[float]:
    """Full-batch AdamW on the practice targets; returns the loss after each step."""
    torch.manual_seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    losses: list[float] = []
    for _ in range(steps):
        logits = model(practice.ids)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            practice.targets.reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses
