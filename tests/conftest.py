from functools import cache
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
_tmp_path_factory: pytest.TempPathFactory | None = None


@pytest.fixture(scope="session", autouse=True)
def _use_pytest_basetemp(tmp_path_factory):
    global _tmp_path_factory
    _tmp_path_factory = tmp_path_factory
    yield
    _tmp_path_factory = None


def _draw_portrait(directory: Path) -> Path:
    path = directory / "sample_portrait.png"
    if not path.is_file():
        image = Image.new("RGB", (256, 448), "#cddbd8")
        draw = ImageDraw.Draw(image)
        draw.ellipse((62, 18, 194, 210), fill="#3f302e")
        draw.rounded_rectangle((41, 175, 215, 460), radius=57, fill="#335773")
        draw.rectangle((109, 143, 147, 199), fill="#b77659")
        draw.ellipse((81, 43, 175, 165), fill="#d79570")
        draw.arc((64, 20, 194, 143), 180, 345, fill="#3f302e", width=23)
        for x in (105, 147):
            draw.ellipse((x, 95, x + 8, 103), fill="#332721")
        draw.arc((115, 115, 143, 137), 10, 170, fill="#8a4b40", width=2)
        image.save(path)
    return path


@cache
def _standalone_sample_dir() -> TemporaryDirectory:
    return TemporaryDirectory(prefix="omnisam-test-")


def get_sample_image(kind: str = "portrait") -> Path:
    if kind == "portrait":
        variables = ("OMNISAM_TEST_IMAGE",)
        asset_names = ("sample_portrait.png",)
    elif kind == "ref":
        variables = ("OMNISAM_TEST_REF_IMAGE", "OMNISAM_TEST_REF")
        asset_names = ("sample_portrait_ref.png", "sample_portrait.png")
    else:
        raise ValueError(f"Unknown sample image kind: {kind}")

    for variable in variables:
        value = os.getenv(variable)
        if value:
            path = Path(value).expanduser()
            if path.is_file():
                return path.resolve()
    for name in asset_names:
        path = REPO_ROOT / "assets" / name
        if path.is_file():
            return path
    if _tmp_path_factory is not None:
        return _draw_portrait(_tmp_path_factory.getbasetemp())
    return _draw_portrait(Path(_standalone_sample_dir().name))


def get_comfy_root() -> Path | None:
    override = os.getenv("OMNISAM_COMFY_ROOT")
    if override:
        root = Path(override).expanduser()
    else:
        from omnisam.backends._runtime import resolve_comfy_root

        try:
            root = resolve_comfy_root()
        except FileNotFoundError:
            return None
    return root.resolve() if root.is_dir() else None


def get_export_python() -> Path | None:
    override = os.getenv("OMNISAM_EXPORT_PYTHON")
    if override:
        path = Path(override).expanduser()
        return path.absolute() if path.is_file() else None
    if find_spec("onnx") is not None:
        return Path(sys.executable)
    for relative in (".export-venv/Scripts/python.exe", ".export-venv/bin/python"):
        path = REPO_ROOT / relative
        if path.is_file():
            return path
    return None


@pytest.fixture(scope="session")
def comfy_root() -> Path:
    root = get_comfy_root()
    if root is None:
        pytest.skip("ComfyUI installation required (set OMNISAM_COMFY_ROOT)")
    return root


@pytest.fixture(scope="session")
def export_python() -> Path:
    python = get_export_python()
    if python is None:
        pytest.skip("ONNX required (install onnx or set OMNISAM_EXPORT_PYTHON)")
    if python == Path(sys.executable):
        has_onnx = find_spec("onnx") is not None
    else:
        probe = subprocess.run(
            [str(python), "-B", "-c", "import importlib.util, sys; sys.exit(importlib.util.find_spec('onnx') is None)"],
            capture_output=True, timeout=10,
        )
        has_onnx = probe.returncode == 0
    if not has_onnx:
        pytest.skip(f"ONNX is unavailable in the export Python: {python}")
    return python


def require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(f"Required model files are unavailable: {', '.join(missing)}")
