import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from weightedit.sandbox import MAX_CODE_CHARS, _os_layer, run_code_edit

W = np.arange(12, dtype=np.float32).reshape(3, 4) - 5


def test_benign_code_returns_the_new_matrix(scratch: Path) -> None:
    result = run_code_edit(W, "W_new = np.clip(W, -1, 1) * math.pi", scratch)
    assert result.ok and result.weight is not None
    assert np.allclose(result.weight, np.clip(W, -1, 1) * np.pi)
    # Methods whose C code imports helpers lazily must work too (a bug seen in the demo).
    lazy = run_code_edit(W, "import numpy\nW_new = np.clip(W, -W.std(), W.std())", scratch)
    assert lazy.ok, lazy.error
    assert "separate process" in result.layers


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import socket\nW_new = W", "not allowed"),
        ("from os import path\nW_new = W", "not allowed"),
        ("open('x.txt', 'w')\nW_new = W", "open"),
        ("np.save('/tmp/weightedit-escape.npy', W)\nW_new = W", "blocked by the sandbox"),
        ("W_new = W[:1]", "shape"),
        ("W_new = W * np.nan", "NaN"),
        ("W_new = [1, 2]", "NumPy array"),
        ("x = 1", "NumPy array"),
        ("eval('1')\nW_new = W", "eval"),
    ],
)
def test_hostile_or_broken_code_is_refused(scratch: Path, code: str, expected: str) -> None:
    result = run_code_edit(W, code, scratch, timeout_seconds=60)
    assert not result.ok
    assert expected in str(result.error)
    assert "/tmp/weightedit-escape.npy" not in [str(p) for p in Path("/tmp").glob("weightedit-*")]


def test_infinite_loop_times_out(scratch: Path) -> None:
    result = run_code_edit(W, "while True:\n    pass", scratch, timeout_seconds=2)
    assert not result.ok and "timed out" in str(result.error)


def test_long_code_and_scratch_cleanup(scratch: Path) -> None:
    assert not run_code_edit(W, "#" * (MAX_CODE_CHARS + 1), scratch).ok
    run_code_edit(W, "W_new = W", scratch)
    assert list(scratch.iterdir()) == []


def test_error_messages_hide_the_scratch_path(scratch: Path) -> None:
    result = run_code_edit(W, "W_new = W[:1]", scratch)
    assert str(scratch) not in str(result.error)


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")
def test_os_layer_blocks_network_even_to_localhost(tmp_path: Path) -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 8830))
    listener.listen(1)
    try:
        probe = (
            "import socket; socket.create_connection(('127.0.0.1', 8830), timeout=2); "
            "print('connected')"
        )
        prefix, layer = _os_layer(tmp_path)
        assert layer is not None
        free = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        boxed = subprocess.run(
            [*prefix, sys.executable, "-c", probe], capture_output=True, text=True
        )
        assert "connected" in free.stdout
        assert "connected" not in boxed.stdout and boxed.returncode != 0
        write = f"open({str(tmp_path.parent / 'outside.txt')!r}, 'w')"
        blocked = subprocess.run([*prefix, sys.executable, "-c", write], capture_output=True)
        assert blocked.returncode != 0
    finally:
        listener.close()
