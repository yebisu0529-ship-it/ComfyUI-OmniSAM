"""Validate OmniSAM release inputs and assemble a checksummed distribution."""

import argparse
import ast
import codecs
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FUSION_WEIGHTS = Path("weights/omni_alpha_fusion_v1.safetensors")
REQUIRED_FILES = (
    "__init__.py", "pyproject.toml", "requirements.txt", "LICENSE", "LICENSE-APACHE",
    "DINOV3_LICENSE.md", "NOTICE", "THIRD_PARTY_LICENSES.md", "README.md",
    "CHANGELOG.md", "app_sdk/omnisam_ort.py", "app_sdk/README.md",
    "app_sdk/requirements.txt", "hf_card/README.md", "hf_card/config.json",
)
RELEASE_DIRS = ("omnisam", "comfyui", "app_sdk", "assets", "scripts", "tests", "hf_card")
EXCLUDED_DIRS = {
    ".git", "dist", "artifacts", "weights", "data", "exports", "cache",
    ".venv", "__pycache__", ".pytest_cache",
}
LEAK_PATTERNS = {
    "local drive path": re.compile(
        r"(?:[A-Za-z]:[/\\]+(?:Users|Co" + r"dex|Com" + r"fyUI|Tools)|(?:^|[\s\"'`(])M:[/\\])",
        re.IGNORECASE,
    ),
    "absolute export venv path": re.compile(
        r"(?:[A-Za-z]:[/\\]|/(?:Users|home)/)[^\r\n]*\.export-venv",
        re.IGNORECASE,
    ),
    "private filename": re.compile("|".join(map(re.escape, (
        "DWD_ULT" + "RAFRAME",
        "mio-" + "baseline",
        "X\u306b\u6295\u7a3f\u3059\u308b\u3084\u3064",
        "Alpha" + "Cut-maxxing",
        "h3-" + "pika",
    ))), re.IGNORECASE),
    "Hugging Face token": re.compile(r"\b" + "h" + "f_" + r"[A-Za-z0-9]{12,}"),
    "OpenAI or Anthropic token": re.compile(r"\b" + "s" + "k-" + r"[A-Za-z0-9_-]{12,}"),
    "Google API key": re.compile(r"\b" + "AI" + "za" + r"[A-Za-z0-9_-]{12,}"),
    "GitHub token": re.compile(r"\b" + "gh" + "p_" + r"[A-Za-z0-9]{12,}"),
}


def walk_files(directory: Path):
    for current, dirs, names in os.walk(directory):
        dirs[:] = [name for name in dirs if name not in EXCLUDED_DIRS]
        for name in names:
            if not name.endswith((".pyc", ".pyo")):
                yield (Path(current) / name).relative_to(REPO_ROOT)


def tracked_files() -> set[Path]:
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=REPO_ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return set(walk_files(REPO_ROOT))
    return {Path(os.fsdecode(name)) for name in result.stdout.split(b"\0") if name}


def release_files() -> dict[Path, Path]:
    files = {Path(name): Path(name) for name in REQUIRED_FILES if "/" not in name}
    if (REPO_ROOT / ".gitignore").is_file():
        files[Path(".gitignore")] = Path(".gitignore")
    for directory in RELEASE_DIRS:
        for path in walk_files(REPO_ROOT / directory):
            files[path] = path
    return files


def scan_leaks(paths: set[Path]) -> list[str]:
    problems = []
    for relative in sorted(paths):
        source = REPO_ROOT / relative
        if source.is_symlink() or not source.is_file():
            continue
        with source.open("rb") as stream:
            sample = stream.read(8192)
        encoding = "utf-8-sig"
        if sample.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF32_LE)):
            encoding = "utf-32"
        elif sample.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
            encoding = "utf-16"
        elif b"\0" in sample:
            continue
        with source.open(encoding=encoding, errors="replace") as stream:
            for line_number, line in enumerate(stream, 1):
                for name, pattern in LEAK_PATTERNS.items():
                    if pattern.search(line):
                        problems.append(f"{relative.as_posix()}:{line_number}: {name}")
    return problems


def validate_structure(strict_assets: bool) -> list[str]:
    errors = [f"Missing required file: {name}" for name in REQUIRED_FILES if not (REPO_ROOT / name).is_file()]
    pyproject = REPO_ROOT / "pyproject.toml"
    if pyproject.is_file():
        try:
            config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"Invalid pyproject.toml: {exc}")
        else:
            if not isinstance(config.get("tool", {}).get("comfy"), dict):
                errors.append("pyproject.toml must define [tool.comfy]")

    sdk_requirements = REPO_ROOT / "app_sdk/requirements.txt"
    if sdk_requirements.is_file():
        for number, line in enumerate(sdk_requirements.read_text(encoding="utf-8-sig").splitlines(), 1):
            if re.search(r"\btorch\b", line.partition("#")[0], re.IGNORECASE):
                errors.append(f"app_sdk/requirements.txt:{number}: torch dependency")

    sdk = REPO_ROOT / "app_sdk/omnisam_ort.py"
    if sdk.is_file():
        try:
            tree = ast.parse(sdk.read_text(encoding="utf-8-sig"))
        except SyntaxError as exc:
            errors.append(f"app_sdk/omnisam_ort.py:{exc.lineno}: invalid Python")
        else:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    imported = [node.module or ""]
                else:
                    continue
                if any(name.partition(".")[0] == "torch" for name in imported):
                    errors.append(f"app_sdk/omnisam_ort.py:{node.lineno}: torch import")

    if strict_assets:
        images = sorted((REPO_ROOT / "assets").glob("*.png"))
        if not images:
            errors.append("assets/ must contain at least one PNG")
        for image in images:
            with image.open("rb") as stream:
                header = stream.read(24)
            if (len(header) != 24 or not header.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
                    or not int.from_bytes(header[16:20], "big") or not int.from_bytes(header[20:24], "big")):
                errors.append(f"Invalid PNG header: {image.relative_to(REPO_ROOT).as_posix()}")
    return errors


def assemble_bundle(output: Path, files: dict[Path, Path]) -> None:
    if output == REPO_ROOT or any(output.is_relative_to(REPO_ROOT / directory) for directory in RELEASE_DIRS):
        raise ValueError("Choose an output directory outside the release source directories.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".release-", dir=output.parent) as temporary:
        staging = Path(temporary)
        checksums = []
        for destination, source in sorted(files.items()):
            target = staging / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / source, target)
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            checksums.append(f"{digest}  {destination.as_posix()}\n")
        (staging / "SHA256SUMS.txt").write_text("".join(checksums), encoding="utf-8", newline="\n")
        if output.is_dir():
            output.rmdir()
        try:
            staging.rename(output)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) != 5:
                raise
            # Some Windows volumes reject directory moves while allowing file moves.
            output.mkdir()
            try:
                for destination in (*sorted(files), Path("SHA256SUMS.txt")):
                    target = output / destination
                    target.parent.mkdir(parents=True, exist_ok=True)
                    (staging / destination).rename(target)
            except OSError:
                if output.resolve() == output:
                    shutil.rmtree(output)
                raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate the release inputs without writing a bundle")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dist/release_bundle", help="New or empty directory for the release bundle (default: dist/release_bundle)")
    parser.add_argument("--include-weights", action="store_true", help="Include the local fusion checkpoint")
    parser.add_argument("--include-onnx", action="store_true", help="Include available ONNX exports and the DINOv3 license")
    parser.add_argument("--strict-assets", action="store_true", help="Require PNG assets and check their headers")
    args = parser.parse_args()

    try:
        files = release_files()
        errors = validate_structure(args.strict_assets)
        if args.include_weights:
            if not (REPO_ROOT / FUSION_WEIGHTS).is_file():
                errors.append(f"Missing requested checkpoint: {FUSION_WEIGHTS.as_posix()}")
            else:
                files[FUSION_WEIGHTS] = FUSION_WEIGHTS
        if args.include_onnx:
            for model in (REPO_ROOT / "exports/onnx").glob("*.onnx"):
                if model.is_file():
                    files[Path("onnx_models") / model.name] = model.relative_to(REPO_ROOT)
                    files[Path("onnx_models/DINOV3_LICENSE.md")] = Path("DINOV3_LICENSE.md")

        # Resolve aliases before copying so an untracked link cannot pull in private files.
        for source in set(files.values()):
            path = REPO_ROOT / source
            if path.resolve() != path or not path.is_file():
                if source.as_posix() not in REQUIRED_FILES:
                    errors.append(f"Release input must be a regular file: {source.as_posix()}")
                elif path.exists():
                    errors.append(f"Release input must not be a link: {source.as_posix()}")
        leaks = scan_leaks(tracked_files() | set(files.values()))
        print(f"Privacy scan: {len(leaks)} leak(s).", flush=True)
        for issue in sorted(errors) + leaks:
            print(issue, file=sys.stderr)
        if errors or leaks:
            return 1
        if args.check_only:
            print("Release checks passed.")
        else:
            assemble_bundle(args.output_dir.expanduser().resolve(), files)
            print(f"Release bundle written to {args.output_dir}")
    except (OSError, ValueError) as exc:
        print(f"Release preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
