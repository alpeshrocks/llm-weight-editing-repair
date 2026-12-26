import json
from pathlib import Path

from weightedit.synth import TOOL_UNIVERSE, generate_examples, generate_split, serialize_call
from weightedit.tasks import build_sets, set_digest, sibling_training_requests
from weightedit.tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def test_byte_tokenizer_round_trips_and_keeps_specials_out() -> None:
    tok = BPETokenizer([])
    text = "Set a timer for 25 minutes. <|end|> é"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.special_id("<|end|>") not in ids
    assert tok.special_id("<|end|>") in tok.encode("<|end|>", allow_special=True)


def test_merges_apply_and_survive_save_and_load(tmp_path: Path) -> None:
    payload = {
        "version": 1,
        "chunk_pattern": r" ?[^\W\d_]+| ?\d| ?_+| ?[^\s\w]+|\s+",
        "merges": [[97, 98]],
        "special_tokens": ["<|pad|>", "<|end|>"],
    }
    path = tmp_path / "tok.json"
    path.write_text(json.dumps(payload))
    tok = BPETokenizer.load(path)
    assert tok.encode("ab") == [256]
    assert tok.vocab_size == 259


def test_generator_is_seeded_and_calls_follow_declaration_order() -> None:
    first = generate_examples(20, seed=5)
    assert first == generate_examples(20, seed=5)
    weather = next(t for t in TOOL_UNIVERSE if t.name == "get_weather")
    example = next(e for e in generate_examples(400, seed=3) if e.call.name == "get_weather")
    text = serialize_call(example.call, weather)
    assert text.index('"city"') < text.index('"unit"')


def test_frozen_sets_match_the_manifest_and_avoid_training_requests() -> None:
    manifest = json.loads((ROOT / "data" / "frozen_sets.json").read_text())
    practice, held = build_sets()
    assert set_digest(practice) == manifest["practice"]["sha256"]
    assert set_digest(held) == manifest["heldout"]["sha256"]
    train = sibling_training_requests()
    requests = [e.request for e in practice + held]
    assert len(set(requests)) == len(requests)
    assert not train & set(requests)


def test_sibling_split_has_disjoint_requests() -> None:
    train, test = generate_split(300, 40, 0)
    assert not {e.request for e in train} & {e.request for e in test}
