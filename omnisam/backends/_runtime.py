from contextlib import contextmanager
import os
from pathlib import Path
import sys


def resolve_comfy_root(comfy_root: str | Path | None = None) -> Path:
    if comfy_root is not None:
        return Path(comfy_root).expanduser().resolve()
    if configured := os.environ.get("OMNISAM_COMFY_ROOT"):
        return Path(configured).expanduser().resolve()

    ancestors = Path(__file__).resolve().parents
    for ancestor in ancestors:
        if (ancestor / "custom_nodes").is_dir() and (ancestor / "models").is_dir():
            return ancestor

    for directory in (*ancestors, Path.home()):
        candidate = directory / "ComfyUI"
        if candidate.is_dir():
            return candidate.resolve()
    return Path("ComfyUI")


DEFAULT_COMFY_ROOT = resolve_comfy_root()
REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = Path(os.environ.get("OMNISAM_WEIGHTS_DIR") or REPO_ROOT / "weights").expanduser().resolve()


@contextmanager
def import_runtime(path: str | Path):
    runtime = Path(path).expanduser().resolve()
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if not runtime.is_dir():
            raise ImportError(f"Runtime directory does not exist: {runtime}")
        root = str(runtime)
        if root not in sys.path:
            sys.path.insert(0, root)
        yield
    except ImportError as exc:
        raise ImportError(
            f"Could not load the ComfyUI runtime from {runtime}. "
            f"Set OMNISAM_COMFY_ROOT to your ComfyUI installation and check its runtime dependencies. {exc}"
        ) from exc
    finally:
        sys.dont_write_bytecode = previous
