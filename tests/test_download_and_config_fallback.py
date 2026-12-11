import hashlib
from pathlib import Path
import sys
from types import ModuleType

import pytest

from omnisam.quant.packer import _resolve_molmo_config_dir

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_assets


def test_resolve_molmo_config_dir_prefers_configured_and_falls_back_to_sibling(tmp_path):
    ckpt_dir = tmp_path / "models" / "omnisam"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "omnisam_v1_unified.safetensors"
    ckpt_path.write_bytes(b"")

    explicit = tmp_path / "explicit_molmo_config"
    explicit.mkdir()
    (explicit / "config.json").write_text("{}", encoding="utf-8")

    sibling = ckpt_dir / "molmo3_config"
    sibling.mkdir()
    (sibling / "config.json").write_text("{}", encoding="utf-8")

    assert _resolve_molmo_config_dir(ckpt_path, explicit) == explicit

    missing = tmp_path / "missing_molmo_config"
    assert _resolve_molmo_config_dir(ckpt_path, missing) == sibling

    (sibling / "config.json").unlink()
    assert _resolve_molmo_config_dir(ckpt_path, missing) == missing


def _install_fake_hf(monkeypatch, remote_files: dict[str, bytes]):
    fake_hub = ModuleType("huggingface_hub")
    fake_utils = ModuleType("huggingface_hub.utils")
    recorded: list[tuple[str, str]] = []

    class FakeHttpError(Exception):
        def __init__(self, status_code: int):
            super().__init__(f"HTTP {status_code}")
            self.response = type("Resp", (), {"status_code": status_code})()

    def hf_hub_download(repo_id: str, filename: str, *, local_dir: str | Path, **_kwargs) -> str:
        recorded.append(("hf_hub_download", repo_id, filename))
        if filename not in remote_files:
            raise FakeHttpError(404)
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(remote_files[filename])
        return str(dest)

    def snapshot_download(repo_id: str, *, local_dir: str | Path, **_kwargs) -> str:
        recorded.append(("snapshot_download", repo_id, "*"))
        base = Path(local_dir)
        for rel, data in remote_files.items():
            if rel.startswith("molmo3_config/"):
                out = base / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
        return str(base)

    fake_utils.HfHubHTTPError = FakeHttpError
    fake_hub.hf_hub_download = hf_hub_download
    fake_hub.snapshot_download = snapshot_download
    fake_hub.utils = fake_utils
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", fake_utils)
    return recorded


def test_download_unified_verifies_checksums_and_installs_targets(monkeypatch, tmp_path):
    weight_bytes = b"unified-checkpoint-payload"
    cfg_bytes = b'{"model_type": "molmo3"}'
    tok_bytes = b'{"version": "1.0"}'
    manifest = "\n".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}"
        for name, content in (
            ("omnisam_v1_unified.safetensors", weight_bytes),
            ("molmo3_config/config.json", cfg_bytes),
            ("molmo3_config/tokenizer.json", tok_bytes),
        )
    ).encode("utf-8")
    remote = {
        "omnisam_v1_unified.safetensors": weight_bytes,
        "molmo3_config/config.json": cfg_bytes,
        "molmo3_config/tokenizer.json": tok_bytes,
        "molmo3_config/.hidden": b"ignored",
        "SHA256SUMS.txt": manifest,
    }
    recorded = _install_fake_hf(monkeypatch, remote)

    fake_repo_root = tmp_path / "repo"
    fake_repo_root.mkdir()
    monkeypatch.setattr(download_assets, "ROOT", fake_repo_root)
    monkeypatch.setattr(download_assets, "check_free_space", lambda *_args, **_kwargs: None)

    monkeypatch.setattr(sys, "argv", ["download_assets.py", "--unified", "--verify-sha256"])
    download_assets.main()

    weights_dir = fake_repo_root / "weights"
    assert (weights_dir / "omnisam_v1_unified.safetensors").read_bytes() == weight_bytes
    assert (weights_dir / "molmo3_config" / "config.json").read_bytes() == cfg_bytes
    assert (weights_dir / "molmo3_config" / "tokenizer.json").read_bytes() == tok_bytes
    assert not (weights_dir / "molmo3_config" / ".hidden").exists()

    comfy_root = tmp_path / "ComfyUI"
    comfy_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_assets.py",
            "--only",
            "unified",
            "--unified-repo",
            "custom/OmniSAM-v1-Unified",
            "--comfy-root",
            str(comfy_root),
            "--verify-sha256",
        ],
    )
    download_assets.main()

    comfy_target = comfy_root / "models" / "omnisam"
    assert (comfy_target / "omnisam_v1_unified.safetensors").read_bytes() == weight_bytes
    assert (comfy_target / "molmo3_config" / "config.json").read_bytes() == cfg_bytes
    assert ("hf_hub_download", "custom/OmniSAM-v1-Unified", "omnisam_v1_unified.safetensors") in recorded


def test_download_unified_raises_on_checksum_mismatch(monkeypatch, tmp_path):
    weight_bytes = b"good-bytes"
    cfg_bytes = b"{}"
    bad_cfg_manifest = (
        f"{hashlib.sha256(weight_bytes).hexdigest()}  omnisam_v1_unified.safetensors\n"
        f"{'0' * 64}  molmo3_config/config.json\n"
    ).encode("utf-8")
    _install_fake_hf(
        monkeypatch,
        {
            "omnisam_v1_unified.safetensors": weight_bytes,
            "molmo3_config/config.json": cfg_bytes,
            "SHA256SUMS.txt": bad_cfg_manifest,
        },
    )

    fake_repo_root = tmp_path / "repo"
    fake_repo_root.mkdir()
    monkeypatch.setattr(download_assets, "ROOT", fake_repo_root)
    monkeypatch.setattr(download_assets, "check_free_space", lambda *_args, **_kwargs: None)

    bad_digest = "f" * 64
    monkeypatch.setattr(sys, "argv", ["download_assets.py", "--unified", "--verify-sha256", bad_digest])
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        download_assets.main()

    monkeypatch.setattr(sys, "argv", ["download_assets.py", "--unified", "--verify-sha256"])
    with pytest.raises(SystemExit, match="molmo3_config/config.json"):
        download_assets.main()
