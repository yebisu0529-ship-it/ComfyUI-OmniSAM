import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from omnisam.backends.ben3 import BEN3Backend
from omnisam.backends.sam31 import SAM31Backend
from omnisam.matting.baseline import matte_from_tracks
from omnisam.types import RouteMode, TrackMaskBundle, select_best_device

from .conftest import get_sample_image, require_files


pytestmark = pytest.mark.real_gpu


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for real-checkpoint tests")
    previous = torch.cuda.current_device()
    device = select_best_device()
    assert torch.cuda.current_device() == previous
    print(f"Device: {device} ({torch.cuda.get_device_name(device)})")
    return device


@pytest.fixture(scope="module")
def source_image(device):
    with Image.open(get_sample_image()) as img:
        rgb = np.array(img.convert("RGB"))
    return torch.from_numpy(rgb).to(device).float() / 255


@pytest.fixture(scope="module")
def sam(device, comfy_root):
    require_files(comfy_root / "models/checkpoints/sam3.1_multiplex_fp16.safetensors")
    return SAM31Backend(comfy_root=comfy_root, device=device)


@pytest.fixture(scope="module")
def ben(device, comfy_root):
    checkpoint = Path(
        os.getenv("OMNISAM_BEN3_WEIGHTS") or comfy_root / "models/background_removal/ben3_fp16.safetensors"
    ).expanduser()
    require_files(checkpoint)
    return BEN3Backend(checkpoint=checkpoint, comfy_root=comfy_root, device=device)


@pytest.fixture(scope="module")
def detection(sam, source_image):
    return sam.detect_image(source_image, text="person")


def test_sam_detection_and_valid_token_polarity(sam, source_image, detection):
    assert list(sam.load_info.missing_keys) == list(sam.load_info.unexpected_keys) == []
    assert sam.tracker.num_multiplex == 16
    raw, raw_valid = sam.encode_raw_clip(["person", "visual"])
    embeddings, valid = sam.encode_english_clip(["person", "visual"])
    assert raw.shape == (2, 32, 1024)
    assert embeddings.shape == (2, 32, 256)
    assert valid.dtype == torch.bool and valid[:, 0].all() and not valid[:, -1].any()
    torch.testing.assert_close(raw_valid, valid)
    with pytest.raises(AssertionError, match="bool"):
        sam.detect_from_embeddings(detection["trunk_out"], embeddings[:1], valid[:1].long())
    with pytest.raises(AssertionError, match="valid tokens"):
        sam.detect_from_embeddings(detection["trunk_out"], embeddings[:1], ~valid[:1])
    mask = detection["target_mask"]
    assert mask.shape == source_image.shape[:2] and torch.isfinite(mask).all()
    assert (mask > 0.5).any()
    assert len(detection["scores"]) >= 1 and detection["scores"][0] >= 0.35
    print(f"SAM keys: {sam.load_info}; CLIP keys: {sam.clip_load_info}")
    print(f"CLIP: raw={tuple(raw.shape)}, resized={tuple(embeddings.shape)}, valid={tuple(valid.shape)}")
    print(f"Detection: target={tuple(mask.shape)}, score={float(detection['scores'][0]):.4f}")


def test_sam_multiplex_tracks_all_six_frames(sam, source_image, detection):
    tile = F.interpolate(source_image.permute(2, 0, 1)[None], (256, 192), mode="bilinear",
                         align_corners=False)[0].permute(1, 2, 0)
    seed = F.interpolate(detection["target_mask"][None, None], (256, 192), mode="bilinear",
                         align_corners=False)[0, 0]
    frame = torch.cat((tile, tile.flip(1)), dim=1)
    empty = torch.zeros_like(seed)
    target = torch.cat((seed, empty), dim=1)
    distractor = torch.cat((empty, seed.flip(1)), dim=1)
    frames = torch.stack([frame.roll(i * 2, dims=1) for i in range(6)])
    result = sam.track_video_multiplex(frames, target, distractor)
    assert result.target_masks.shape == (6, 256, 384)
    assert result.distractor_masks.shape == (6, 256, 384)
    for masks in (result.target_masks, result.distractor_masks):
        assert masks.device.type == "cpu" and masks.dtype == torch.bool
    assert len(result.scores) == 2
    target_areas = result.target_masks.sum(dim=(1, 2))
    distractor_areas = result.distractor_masks.sum(dim=(1, 2))
    assert (target_areas > 0).all() and (distractor_areas > 0).all()
    assert (result.target_masks[:, :, :192].sum(dim=(1, 2)) > target_areas * 0.8).all()
    assert (result.distractor_masks[:, :, 192:].sum(dim=(1, 2)) > distractor_areas * 0.8).all()
    print(f"Multiplex: target={tuple(result.target_masks.shape)}, distractor={tuple(result.distractor_masks.shape)}")
    print(f"Target pixels per frame: {target_areas.int().tolist()}")
    print(f"Distractor pixels per frame: {distractor_areas.int().tolist()}")


def test_sam_box_and_point_prompts(sam, source_image, detection):
    box = tuple(detection["boxes"][0].tolist())
    y, x = (detection["target_mask"] > 0.5).nonzero().float().mean(dim=0).tolist()
    box_result = sam.detect_image(source_image, boxes=[box])
    point_result = sam.detect_image(source_image, points=[(x, y, 1)])
    for result in (box_result, point_result):
        assert result["target_mask"][round(y), round(x)] > 0.5
    coarse_logits = torch.logit(detection["target_mask"].clamp(1e-4, 1 - 1e-4))
    for mask in (sam.segment_box(source_image, box), sam.confirm_foreground_mask(source_image, coarse_logits)):
        assert mask.shape == source_image.shape[:2] and mask.dtype == torch.float32
        assert torch.isfinite(mask).all()
        assert mask[round(y), round(x)] > 0.5


def test_sam_multiplex_bootstraps_from_text(sam, source_image):
    result = sam.track_video_multiplex(source_image[None], text_prompts="person")
    assert result.target_masks.shape == (1, *source_image.shape[:2])
    assert result.target_masks.any() and result.scores[0] > 0.45


def test_sam_scene_cut_reidentifies(sam, source_image, detection):
    mask = detection["target_mask"]
    frames = torch.stack((source_image, source_image.flip(1)))
    called = []

    def reidentify(frame, index):
        called.append(index)
        torch.testing.assert_close(frame, frames[index])
        return mask.flip(1)

    result = sam.track_video_multiplex(frames, mask, cut_frames=[1], reid_fn=reidentify)
    assert called == result.cut_frames == [1]
    assert result.source_mode is RouteMode.FULL_SEMANTIC
    assert (result.target_masks[1] == (mask.cpu().flip(1) > 0.5)).float().mean() > 0.98


def test_ben3_checkpoint_and_features(ben, source_image):
    image = F.interpolate(source_image.permute(2, 0, 1)[None], (128, 192), mode="bilinear",
                          align_corners=False)
    output = ben.forward_with_features(image)
    assert list(ben.load_info.missing_keys) == list(ben.load_info.unexpected_keys) == []
    assert output.hyp_logits.shape == (1, 3, 128, 192)
    assert output.aux_logits.shape == (1, 3)
    assert output.dpt_feat_half.shape == (1, 64, 64, 96)
    assert output.dpt_path1.shape == (1, 256, 32, 48)
    shapes = [tuple(t.shape) for t in (output.hyp_logits, output.aux_logits, output.dpt_feat_half, output.dpt_path1)]
    assert torch.isfinite(output.hyp_logits).all()
    print(f"BEN3 keys: {ben.load_info}; hypothesis, auxiliary, half, path1: {shapes}")


def test_sam_ben3_full_guided_baseline(ben, source_image, detection):
    seeds = TrackMaskBundle(
        detection["target_mask"][None], detection["distractor_mask"][None],
        detection["scores"].tolist(), [], RouteMode.FAST_SAM3,
    )
    result = matte_from_tracks(source_image[None], seeds, ben)
    soft_count = ((result.alpha > 0.05) & (result.alpha < 0.95)).sum().item()
    assert soft_count > 0
    assert result.alpha.dtype == result.fg_rgb.dtype == torch.float32
    assert result.rgba.shape == (1, *source_image.shape[:2], 4)
    assert torch.isfinite(result.fg_rgb).all() and result.fg_rgb.min() >= 0 and result.fg_rgb.max() <= 1
    assert result.alpha.min() == 0 and result.alpha.max() == 1
    print(f"Guided matte: alpha={tuple(result.alpha.shape)}, fg_rgb={tuple(result.fg_rgb.shape)}, "
          f"rgba={tuple(result.rgba.shape)}, soft pixels={soft_count}")
