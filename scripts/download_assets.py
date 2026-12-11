import argparse
import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FUSION_WEIGHTS = "omni_alpha_fusion_v1.safetensors"
UNIFIED_WEIGHTS = "omnisam_v1_unified.safetensors"
DEFAULT_HF_REPO = "StudioYebisu-ship-it/OmniSAM"
DEFAULT_UNIFIED_HF_REPO = "StudioYebisu-ship-it/OmniSAM-v1-Unified"
COMFY_MODELS = {
    "sam": ("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors"),
    "ben3": ("StudioYebisu-ship-it/BEN3-safetensors-ComfyUI", "ben3_fp16.safetensors"),
}
PLATO_KEY = "platos_keys/molmo3_4b_to_sam31_v12_openworld_28x28_L16_22_28.safetensors"
DONOR = "donors/molmo3_4b_int8_convrot.safetensors"
CONFIG_FILES = (
    "config.json", "*.py", "processor_config.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "chat_template.jinja", "special_tokens_map.json", "merges.txt", "vocab.json",
)
MATTING_SHARDS = (
    ("nobg/AIM-500", "data/test-00000-of-00001.parquet"),
    ("nobg/P3M-10K", "data/P3M_500_NP-00000-of-00001.parquet"),
    ("nobg/P3M-10K", "data/train-00000-of-00011.parquet"),
    ("nobg/am2k-rgba", "data/train-00000-of-00018.parquet"),
)
HF_REVISIONS = {
    "allenai/Molmo3-4B": "652d8f8166420a34bab1cde0a841290eb1c43f4d",
    "Alissonerdx/SuperSAM": "574e7d6216665b776c98ffb9e49b4ec8c7a1ef07",
    "nobg/AIM-500": "d448a90ad3769eae2264086724cf7c8d03404a3b",
    "nobg/P3M-10K": "aaf6d9e153512212d180890b722a704b250aeb93",
    "nobg/am2k-rgba": "ffffc53e399b42cd84e6d0998254c976d050f8ee",
}


def check_free_space(path: Path, minimum_gb: int) -> None:
    free_gb = shutil.disk_usage(path).free / 10**9
    print(f"{path} free space: {free_gb:.2f} GB", flush=True)
    if free_gb < minimum_gb:
        raise SystemExit(f"At least {minimum_gb} GB of free disk space is required")


def _parse_sha256sums(manifest: Path) -> dict[str, str]:
    """Parse a SHA256SUMS.txt file into relative-path -> lowercase hex digest mappings."""
    hashes: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2:
            digest, filename = fields
            hashes[filename.lstrip("*").removeprefix("./")] = digest.lower()
    return hashes


def _verify_file_sha256(path: Path, expected: str, label: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected.lower():
        raise SystemExit(f"SHA-256 mismatch for {label}: expected {expected}, got {actual}")


def _raise_hf_unavailable(exc: Exception, repo: str, destination: Path, repo_flag: str) -> None:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status not in (401, 403, 404):
        raise exc
    raise SystemExit(
        f"Release asset unavailable at https://huggingface.co/{repo} (HTTP {status}). "
        "If gated, request access and sign in with the Hugging Face CLI. "
        "If unpublished, obtain the weight and its SHA-256 from the release maintainer "
        f"and install the verified file manually at {destination}. "
        "If only SHA256SUMS.txt is missing, pass --verify-sha256 DIGEST. "
        f"Use {repo_flag} to select a different repository."
    ) from None


def download_fusion(repo: str, expected: str | None) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    destination = ROOT / "weights" / FUSION_WEIGHTS
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fusion-", dir=destination.parent) as staging:
        try:
            if expected == "manifest":
                manifest = Path(hf_hub_download(repo, "SHA256SUMS.txt", local_dir=staging))
                hashes = _parse_sha256sums(manifest)
                expected = hashes.get(FUSION_WEIGHTS) or hashes.get(f"weights/{FUSION_WEIGHTS}")
                if not expected or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                    raise SystemExit(f"SHA256SUMS.txt has no valid digest for {FUSION_WEIGHTS}")
            weight = Path(hf_hub_download(repo, FUSION_WEIGHTS, local_dir=staging))
        except HfHubHTTPError as exc:
            _raise_hf_unavailable(exc, repo, destination, "--hf-repo")

        if expected:
            _verify_file_sha256(weight, expected, FUSION_WEIGHTS)
        weight.replace(destination)
    return destination


def download_unified(
    repo: str,
    expected: str | None,
    comfy_root: Path | None = None,
    *,
    include_molmo_config: bool = True,
) -> Path:
    """Download the pre-packed OmniSAM unified checkpoint and sibling molmo3_config."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.utils import HfHubHTTPError

    target_dir = (comfy_root / "models" / "omnisam") if comfy_root is not None else (ROOT / "weights")
    target_dir.mkdir(parents=True, exist_ok=True)
    check_free_space(target_dir, 8)
    destination = target_dir / UNIFIED_WEIGHTS

    with tempfile.TemporaryDirectory(prefix=".unified-", dir=target_dir) as staging:
        manifest_hashes: dict[str, str] | None = None
        weight_digest = expected
        try:
            if expected == "manifest":
                manifest = Path(hf_hub_download(repo, "SHA256SUMS.txt", local_dir=staging))
                manifest_hashes = _parse_sha256sums(manifest)
                weight_digest = manifest_hashes.get(UNIFIED_WEIGHTS) or manifest_hashes.get(f"weights/{UNIFIED_WEIGHTS}")
                if not weight_digest or not re.fullmatch(r"[0-9a-fA-F]{64}", weight_digest):
                    raise SystemExit(f"SHA256SUMS.txt has no valid digest for {UNIFIED_WEIGHTS}")
            weight = Path(hf_hub_download(repo, UNIFIED_WEIGHTS, local_dir=staging))
            if include_molmo_config:
                snapshot_download(repo, local_dir=staging, allow_patterns=["molmo3_config/*"])
        except HfHubHTTPError as exc:
            _raise_hf_unavailable(exc, repo, destination, "--unified-repo")

        if weight_digest:
            _verify_file_sha256(weight, weight_digest, UNIFIED_WEIGHTS)

        staged_config_dir = Path(staging) / "molmo3_config"
        staged_configs: list[Path] = []
        if include_molmo_config and staged_config_dir.is_dir():
            for src_file in sorted(staged_config_dir.iterdir()):
                if not src_file.is_file() or src_file.name.startswith("."):
                    continue
                rel = f"molmo3_config/{src_file.name}"
                if manifest_hashes is not None and rel in manifest_hashes:
                    cfg_digest = manifest_hashes[rel]
                    if not re.fullmatch(r"[0-9a-fA-F]{64}", cfg_digest):
                        raise SystemExit(f"SHA256SUMS.txt has no valid digest for {rel}")
                    _verify_file_sha256(src_file, cfg_digest, rel)
                staged_configs.append(src_file)

        if staged_configs:
            config_dest = target_dir / "molmo3_config"
            config_dest.mkdir(parents=True, exist_ok=True)
            for src_file in staged_configs:
                dest_file = config_dest / src_file.name
                fd, tmp_name = tempfile.mkstemp(dir=config_dest, prefix=f".{src_file.name}.")
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    shutil.copyfile(src_file, tmp_path)
                    tmp_path.replace(dest_file)
                finally:
                    tmp_path.unlink(missing_ok=True)

        weight.replace(destination)
    return destination


def download_datasets() -> None:
    from huggingface_hub import hf_hub_download

    check_free_space(ROOT, 25)
    for repo, filename in MATTING_SHARDS:
        local = ROOT / "data/raw_parquet" / repo.split("/")[1]
        print(
            hf_hub_download(
                repo,
                filename,
                revision=HF_REVISIONS[repo],
                repo_type="dataset",
                local_dir=local,
                token=False,
            ),
            flush=True,
        )
        check_free_space(ROOT, 20)


def download_molmo_bridge() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    check_free_space(ROOT, 25)
    raw_dir = ROOT / "weights/raw"
    for filename in (PLATO_KEY, DONOR):
        print(
            hf_hub_download(
                "Alissonerdx/SuperSAM",
                filename,
                revision=HF_REVISIONS["Alissonerdx/SuperSAM"],
                local_dir=raw_dir,
            ),
            flush=True,
        )
    print(snapshot_download(
        "allenai/Molmo3-4B",
        revision=HF_REVISIONS["allenai/Molmo3-4B"],
        local_dir=ROOT / "weights/molmo3_config",
        allow_patterns=CONFIG_FILES,
    ), flush=True)
    check_free_space(ROOT, 20)


def download_comfy_model(asset: str, root: Path) -> Path:
    from huggingface_hub import hf_hub_download

    repo, filename = COMFY_MODELS[asset]
    model_root = root / "models"
    if asset == "ben3":
        model_root /= "background_removal"
    return Path(hf_hub_download(repo, filename, local_dir=model_root))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OmniSAM model weights and training assets.")
    assets = parser.add_mutually_exclusive_group(required=True)
    assets.add_argument("--sam", action="store_const", dest="asset", const="sam", help="Download the SAM 3.1 ComfyUI checkpoint")
    assets.add_argument("--ben3", action="store_const", dest="asset", const="ben3", help="Download the BEN3 ComfyUI checkpoint")
    assets.add_argument("--molmo-bridge", "--molmo3", action="store_const", dest="asset", const="molmo3", help="Download the compact Molmo bridge assets")
    assets.add_argument("--matting-data", "--datasets", action="store_const", dest="asset", const="datasets", help="Download the four Unit 3 parquet shards")
    assets.add_argument("--fusion-weights", action="store_const", dest="asset", const="fusion", help="Download the OmniSAM fusion release weights")
    assets.add_argument("--unified", action="store_const", dest="asset", const="unified", help="Download the pre-packed OmniSAM unified checkpoint and Molmo3 config")
    assets.add_argument("--all", action="store_const", dest="asset", const="all", help="Download all models, bridge assets, and dataset shards")
    assets.add_argument("--only", dest="asset", choices=("sam", "ben3", "molmo3", "datasets", "fusion", "unified"))
    parser.add_argument("--comfy-root", type=Path, help="ComfyUI root for --sam, --ben3, or optional --unified target")
    parser.add_argument("--hf-repo", default=os.environ.get("OMNISAM_HF_REPO") or DEFAULT_HF_REPO, help="Hugging Face repository for the fusion weights")
    parser.add_argument("--unified-repo", default=os.environ.get("OMNISAM_UNIFIED_HF_REPO") or DEFAULT_UNIFIED_HF_REPO, help="Hugging Face repository for the unified checkpoint")
    parser.add_argument("--verify-sha256", nargs="?", const="manifest", metavar="DIGEST", help="Verify fusion or unified weights against a supplied SHA-256 or the release SHA256SUMS.txt")
    args = parser.parse_args()

    if args.verify_sha256:
        if args.asset not in ("fusion", "unified", "all"):
            parser.error("--verify-sha256 requires --fusion-weights, --unified, --only fusion|unified, or --all")
        if args.verify_sha256 != "manifest" and not re.fullmatch(r"[0-9a-fA-F]{64}", args.verify_sha256):
            parser.error("--verify-sha256 expects a 64-character hexadecimal digest")

    selected = ("fusion", "sam", "ben3", "molmo3", "datasets") if args.asset == "all" else (args.asset,)
    root: Path | None = None
    if any(asset in COMFY_MODELS for asset in selected):
        raw_root = args.comfy_root or os.environ.get("OMNISAM_COMFY_ROOT")
        if not raw_root:
            parser.error("SAM and BEN3 downloads require --comfy-root or OMNISAM_COMFY_ROOT")
        root = Path(raw_root).expanduser().resolve()
        if not root.is_dir():
            parser.error(f"ComfyUI root is not a directory: {root}")
    elif "unified" in selected and args.comfy_root is not None:
        root = args.comfy_root.expanduser().resolve()
        if not root.is_dir():
            parser.error(f"ComfyUI root is not a directory: {root}")

    for asset in selected:
        if asset in COMFY_MODELS:
            print(download_comfy_model(asset, root), flush=True)
        elif asset == "fusion":
            print(download_fusion(args.hf_repo, args.verify_sha256), flush=True)
        elif asset == "unified":
            print(download_unified(args.unified_repo, args.verify_sha256, root), flush=True)
        elif asset == "molmo3":
            download_molmo_bridge()
        else:
            download_datasets()


if __name__ == "__main__":
    main()
