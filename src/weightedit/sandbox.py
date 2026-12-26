"""Run matrix-editing code written by a model in a separate, locked-down process.

The model writes a few lines of NumPy that read `W` and set `W_new`. That code never
runs in this process. Each call gets a fresh directory under the scratch root and a
new Python process with several independent layers:

1. a wall-clock timeout, a CPU-time limit and a file-size limit;
2. an empty environment, isolated mode (`-I`) and no bytecode writes;
3. an audit hook installed before the code runs, which refuses sockets, new
   processes, native libraries, deletions and file writes other than the one output;
4. builtins without `open`, `eval` or `exec`, and an import function that admits only
   NumPy and math;
5. on macOS, `sandbox-exec` with a profile that denies all network access and every
   file write outside the scratch directory; on Linux, `unshare -rn` (a new network
   namespace with no interfaces) when the kernel allows it.

Layers 3 and 4 are not a security boundary on their own (Python-level sandboxes can
be escaped); layer 5 and the process boundary are. The result records which layers
were active so the report can say so.
"""

import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_CODE_CHARS = 4000
OUTPUT_FILE = "W_new.npy"

_RUNNER = r"""
import math, os, sys
import numpy as np

work = sys.argv[1]
output = os.path.join(work, "W_new.npy")
W = np.load(os.path.join(work, "W.npy"))
with open(os.path.join(work, "edit.py"), encoding="utf-8") as handle:
    source = handle.read()
compiled = compile(source, "edit.py", "exec")

BLOCKED_EVENTS = {
    "socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
    "os.forkpty", "os.kill", "os.remove", "os.rename", "os.rmdir", "os.unlink", "os.chmod",
    "shutil.rmtree", "ctypes.dlopen", "ctypes.dlsym", "ctypes.cdata", "urllib.Request",
    "webbrowser.open", "code.__new__",
}
BLOCKED_IMPORTS = {
    "socket", "subprocess", "ctypes", "urllib", "http", "ssl", "multiprocessing", "shutil",
    "asyncio", "pty", "signal", "importlib", "pickle", "marshal", "webbrowser", "ftplib",
    "smtplib", "requests", "httpx", "torch",
}
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

def audit(event, args):
    if event in BLOCKED_EVENTS:
        raise PermissionError("blocked by the sandbox: " + event)
    if event == "import" and str(args[0]).split(".")[0] in BLOCKED_IMPORTS:
        raise PermissionError("blocked by the sandbox: import " + str(args[0]))
    if event == "open":
        path, mode, flags = args[0], args[1], args[2]
        writing = (mode is not None and any(c in str(mode) for c in "wax+")) or (
            mode is None and isinstance(flags, int) and flags & WRITE_FLAGS
        )
        if writing and os.path.realpath(str(path)) != os.path.realpath(output):
            raise PermissionError("blocked by the sandbox: write to " + str(path))

BUILTINS = __builtins__.__dict__ if hasattr(__builtins__, "__dict__") else __builtins__
REAL_IMPORT = BUILTINS["__import__"]

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    # NumPy's C code imports helper modules lazily through the calling frame's builtins,
    # so an import function must exist; it admits only NumPy and math.
    if level != 0 or name.split(".")[0] not in ("numpy", "math"):
        raise ImportError("import of " + repr(name) + " is not allowed in the sandbox")
    return REAL_IMPORT(name, globals, locals, fromlist, level)

SAFE = {"__import__": guarded_import}
SAFE.update({name: BUILTINS[name]
        for name in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
                     "list", "max", "min", "pow", "range", "reversed", "round", "slice",
                     "sorted", "str", "sum", "tuple", "zip", "isinstance", "ValueError",
                     "Exception", "print")})
sys.addaudithook(audit)
namespace = {"np": np, "math": math, "W": W.copy(), "__builtins__": SAFE}
exec(compiled, namespace)
result = namespace.get("W_new")
if not isinstance(result, np.ndarray):
    raise ValueError("the code must assign a NumPy array to W_new")
if result.shape != W.shape:
    raise ValueError("W_new has shape %s but W has shape %s" % (result.shape, W.shape))
if not np.all(np.isfinite(result)):
    raise ValueError("W_new contains NaN or infinite values")
np.save(output, result.astype(np.float32))
"""


@dataclass
class SandboxResult:
    ok: bool
    weight: np.ndarray | None = None
    error: str | None = None
    layers: list[str] = field(default_factory=list)


def _os_layer(workdir: Path) -> tuple[list[str], str | None]:
    """Command prefix that cuts network access and confines writes, where available."""
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        real = os.path.realpath(workdir)
        profile = (
            "(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (subpath "{real}") (literal "/dev/null"))'
        )
        return [
            "/usr/bin/sandbox-exec",
            "-p",
            profile,
        ], "sandbox-exec: no network, writes only in its directory"
    unshare = shutil.which("unshare")
    if sys.platform.startswith("linux") and unshare is not None:
        probe = subprocess.run([unshare, "-rn", "true"], capture_output=True, check=False)  # noqa: S603
        if probe.returncode == 0:
            return [unshare, "-rn"], "unshare: empty network namespace"
    return [], None


def _limits(cpu_seconds: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2**20, 64 * 2**20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_code_edit(
    weight: np.ndarray, code: str, scratch_root: Path, timeout_seconds: float = 30.0
) -> SandboxResult:
    """Run `code` against a copy of `weight` and return the new matrix or a readable error."""
    if len(code) > MAX_CODE_CHARS:
        return SandboxResult(ok=False, error=f"code is longer than {MAX_CODE_CHARS} characters")
    scratch_root.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="edit-", dir=scratch_root))
    layers = [
        "separate process",
        "timeout",
        "cpu and file-size limits",
        "audit hook",
        "import allowlist",
    ]
    try:
        np.save(workdir / "W.npy", weight.astype(np.float32))
        (workdir / "edit.py").write_text(code, encoding="utf-8")
        (workdir / "runner.py").write_text(_RUNNER, encoding="utf-8")
        prefix, os_layer = _os_layer(workdir)
        if os_layer is not None:
            layers.append(os_layer)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(workdir),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        command = [*prefix, sys.executable, "-I", "-B", str(workdir / "runner.py"), str(workdir)]
        cpu = max(1, int(timeout_seconds))
        try:
            completed = subprocess.run(  # noqa: S603 - argument vector, no shell
                command,
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                preexec_fn=lambda: _limits(cpu),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                ok=False, error=f"timed out after {timeout_seconds:.0f} s", layers=layers
            )
        # The CPU limit equals the wall-clock timeout, so a busy loop can hit it first
        # (SIGXCPU, then SIGKILL at the hard limit). Report that as a timeout too.
        if completed.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
            return SandboxResult(ok=False, error=f"timed out (CPU limit of {cpu} s)", layers=layers)
        output = workdir / OUTPUT_FILE
        if completed.returncode != 0 or not output.exists():
            text = (completed.stderr or completed.stdout).replace(
                os.path.realpath(workdir), "<sandbox>"
            )
            tail = text.replace(str(workdir), "<sandbox>").strip().splitlines()[-3:]
            return SandboxResult(
                ok=False, error=" | ".join(tail)[-600:] or "code failed", layers=layers
            )
        return SandboxResult(ok=True, weight=np.load(output), layers=layers)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
