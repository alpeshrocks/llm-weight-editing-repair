import torch
from torch import Tensor, nn

from weightedit.gpt import GPT, load_model, save_model
from weightedit.tasks import EncodedSet, score


class Oracle(nn.Module):
    """Returns logits that put all mass on the stored targets, optionally wrong at one row."""

    def __init__(self, data: EncodedSet, vocab: int, break_row: int | None = None) -> None:
        super().__init__()
        self.data, self.vocab, self.break_row = data, vocab, break_row

    def forward(self, ids: Tensor) -> Tensor:
        rows = [
            next(i for i in range(len(self.data)) if torch.equal(self.data.ids[i], r)) for r in ids
        ]
        logits = torch.zeros(ids.shape[0], ids.shape[1], self.vocab)
        for out, row in enumerate(rows):
            target = self.data.targets[row].clamp(min=0)
            logits[out, torch.arange(ids.shape[1]), target] = 50.0
            if row == self.break_row:
                position = int((self.data.targets[row] != -100).nonzero()[0])
                logits[out, position, (target[position] + 1) % self.vocab] = 100.0
        return logits


def test_score_is_exact_match_under_teacher_forcing(practice: EncodedSet, tokenizer) -> None:
    perfect = score(Oracle(practice, tokenizer.vocab_size), practice)  # type: ignore[arg-type]
    assert perfect.accuracy == 1.0
    assert perfect.mean_logprob > -1e-3
    broken = score(Oracle(practice, tokenizer.vocab_size, 3), practice, batch_size=3)  # type: ignore[arg-type]
    assert broken.n_correct == len(practice) - 1
    assert broken.correct[3] is False


def test_targets_cover_the_call_and_end_token(practice: EncodedSet, tokenizer) -> None:
    row = practice.targets[0]
    decoded = tokenizer.decode(row[row != -100].tolist())
    assert decoded.startswith('{"name":') and decoded.endswith("<|end|>")


def test_right_padding_cannot_change_earlier_positions(
    tiny_model: GPT, practice: EncodedSet
) -> None:
    ids = practice.ids[:1]
    last = int((practice.targets[0] != -100).nonzero()[-1]) + 1
    full = tiny_model(ids)[0, :last]
    trimmed = tiny_model(ids[:, :last])[0]
    assert torch.allclose(full, trimmed, atol=1e-5)


def test_checkpoint_round_trip(tiny_model: GPT, tmp_path) -> None:
    path = tmp_path / "m.pt"
    save_model(tiny_model, path)
    loaded = load_model(path)
    ids = torch.randint(0, tiny_model.config.vocab_size, (2, 9))
    assert torch.allclose(loaded(ids), tiny_model(ids))
    assert loaded.lm_head.weight is loaded.tok_emb.weight
