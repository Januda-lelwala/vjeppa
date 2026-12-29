import copy

import av
import numpy as np
import pytest
import torch

from vjepa2 import (ACPredictor, ACWorldModel, AttentiveClassifier, MaskCollator, MaskGenerator, Predictor, VJEPA2,
                    VisionTransformer, load_official_checkpoint)
from vjepa2.data import EvalTransform, MovingDiscs, ReachingDiscs, TrainTransform, VideoDataset, read_clip
from vjepa2.optim import warmup_cosine
from vjepa2.planning import fit_rotation, plan

GRID = (4, 4, 4)


def tiny_encoder():
    return VisionTransformer(embed_dim=48, depth=2, num_heads=2, patch_size=8)


def tiny_model():
    return VJEPA2(tiny_encoder(), Predictor(GRID[1:], 48, 24, depth=2, num_heads=2))


def tiny_world_model():
    return ACWorldModel(tiny_encoder(), ACPredictor(GRID[1:], 48, 48, depth=2, num_heads=2))


def make_masks(batch=2):
    return [MaskGenerator(GRID, 4, (0.15, 0.15))(batch, seed=0), MaskGenerator(GRID, 1, (0.6, 0.6))(batch, seed=1)]


def test_masks_split_the_grid():
    context, target = MaskGenerator((8, 16, 16), 8, (0.15, 0.15))(6, seed=3)
    for c, t in zip(context, target):
        assert not set(c.tolist()) & set(t.tolist())
        assert len(c.unique()) == len(c) and t.max() < 8 * 16 * 16
    context, target = MaskGenerator((8, 16, 16), 2, (0.7, 0.7))(1, seed=3)
    assert context.numel() + target.numel() == 8 * 16 * 16


def test_impossible_masks_raise():
    with pytest.raises(RuntimeError):
        MaskGenerator(GRID, 1, (1.0, 1.0), aspect_ratio=(1.0, 1.0))(2, seed=0)


def test_encoder_with_all_tokens_kept_matches_unmasked():
    encoder, x = tiny_encoder(), torch.randn(2, 3, 8, 32, 32)
    ids = torch.arange(64).expand(2, -1)
    torch.testing.assert_close(encoder(x), encoder(x, ids))
    order = torch.randperm(64)
    torch.testing.assert_close(encoder(x)[:, order], encoder(x, ids[:, order]), atol=1e-4, rtol=1e-4)


def test_encoder_ignores_hidden_pixels():
    encoder, x = tiny_encoder(), torch.randn(1, 3, 8, 32, 32)
    changed = x.clone()
    changed[:, :, :2, :8, :8] += 10  # token 0
    ids = torch.arange(1, 64)[None]
    torch.testing.assert_close(encoder(x, ids), encoder(changed, ids))


def test_image_is_a_static_clip():
    encoder, image = tiny_encoder(), torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(encoder(image), encoder(image.unsqueeze(2).repeat(1, 1, 2, 1, 1)))


def test_gradients_and_ema():
    model, masks = tiny_model(), make_masks()
    loss, _ = model(torch.randn(2, 3, 8, 32, 32), masks)
    loss.backward()
    assert all(p.grad is not None for m in (model.encoder, model.predictor) for p in m.parameters())
    assert all(p.grad is None for p in model.target_encoder.parameters())
    old = copy.deepcopy(model.target_encoder.norm.weight)
    with torch.no_grad():
        model.encoder.norm.weight.add_(1.0)
    model.update_target(0.9)
    torch.testing.assert_close(model.target_encoder.norm.weight, old + 0.1)


def test_activation_checkpointing_changes_nothing():
    model, masks, x = tiny_model(), make_masks(), torch.randn(2, 3, 8, 32, 32)
    model(x, masks)[0].backward()
    expected = [p.grad.clone() for p in model.encoder.parameters()]
    model.zero_grad()
    model.encoder.checkpointing = model.predictor.checkpointing = True
    model(x, masks)[0].backward()
    for a, b in zip(expected, model.encoder.parameters()):
        torch.testing.assert_close(a, b.grad)


def test_world_model_is_causal():
    predictor = tiny_world_model().predictor
    z, a, s = torch.randn(1, 3 * 16, 48), torch.randn(1, 3, 7), torch.randn(1, 3, 7)
    out = predictor(z, a, s)
    z2, a2, s2 = z.clone(), a.clone(), s.clone()
    z2[:, 32:] += 1
    a2[:, 2] += 1
    s2[:, 2] += 1
    changed = predictor(z2, a2, s2)
    torch.testing.assert_close(out[:, :32], changed[:, :32])
    assert not torch.allclose(out[:, 32:], changed[:, 32:])


def test_world_model_loss_and_plan():
    model = tiny_world_model()
    a, b = model(torch.randn(2, 3, 4, 32, 32), torch.randn(2, 3, 7), torch.randn(2, 4, 7))
    (a + b).backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.predictor.parameters())
    actions = plan(model, torch.randn(3, 32, 32), torch.randn(3, 32, 32), torch.zeros(7), horizon=2, samples=16,
                   elites=4, iterations=2, action_dims=(0, 1))
    assert actions.shape == (2, 7) and actions.abs().max() <= 0.05 and (actions[:, 2:] == 0).all()


def test_classifier_shape():
    assert AttentiveClassifier(48, 5, num_heads=2, depth=3)(torch.randn(2, 10, 48)).shape == (2, 5)


def test_official_checkpoint_format(tmp_path):
    source, target = tiny_model(), tiny_model()
    prefixed = {f"module.backbone.{k}": v for k, v in source.target_encoder.state_dict().items()}
    prefixed["module.backbone.pos_embed"] = torch.zeros(1)
    path = tmp_path / "official.pt"
    torch.save({"target_encoder": prefixed, "encoder": {},
                "predictor": {f"module.backbone.{k}": v for k, v in source.predictor.state_dict().items()}}, path)
    load_official_checkpoint(path, target.encoder, target.predictor)
    torch.testing.assert_close(target.encoder.state_dict(), source.target_encoder.state_dict())
    torch.testing.assert_close(target.predictor.state_dict(), source.predictor.state_dict())


def test_schedule():
    args = dict(warmup=10, total=100, start_lr=0.1, lr=1.0, final_lr=0.2)
    assert warmup_cosine(5, **args) == pytest.approx(0.55)
    assert warmup_cosine(10, **args) == pytest.approx(1.0)
    assert warmup_cosine(100, **args) == warmup_cosine(200, **args) == pytest.approx(0.2)


@pytest.fixture
def video(tmp_path):
    """Two seconds at 10 fps, where frame i has brightness 10 * i."""
    path = tmp_path / "my clip.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        for i in range(20):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 10 * i, np.uint8), format="rgb24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


def test_read_clip_picks_frames_by_time(video):
    clip = read_clip(video, num_frames=4, fps=2, random_start=False)
    assert clip.shape == (4, 48, 64, 3)
    np.testing.assert_allclose(clip.mean(axis=(1, 2, 3)), [0, 50, 100, 150], atol=6)
    late = read_clip(video, num_frames=2, fps=2, random_start=False)  # starts at 0.5 s
    np.testing.assert_allclose(late.mean(axis=(1, 2, 3)), [50, 100], atol=6)
    short = read_clip(video, num_frames=8, fps=2, random_start=False)  # runs past the end
    np.testing.assert_allclose(short.mean(axis=(1, 2, 3))[-4:], [190] * 4, atol=6)


def test_video_dataset(video, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    (tmp_path / "list.txt").write_text(f"{video} 3\n")
    clip, label = VideoDataset(tmp_path / "list.txt", 4, 4, TrainTransform(32))[0]
    assert clip.shape == (3, 4, 32, 32) and label == 3
    (tmp_path / "bad.txt").write_text(f"{broken} 0\n{tmp_path / 'missing.mp4'} 0\n")
    with pytest.warns(UserWarning), pytest.raises(RuntimeError):
        VideoDataset(tmp_path / "bad.txt", 4, 4, EvalTransform(32))[0]


def test_synthetic_data_and_collator():
    data = MovingDiscs(4, 8, 32)
    torch.testing.assert_close(data[1][0], data[1][0])
    collator = MaskCollator([MaskGenerator(GRID, 2, (0.3, 0.3))])
    (clips, labels), masks = collator([data[0], data[1]])
    assert clips.shape == (2, 3, 8, 32, 32) and len(labels) == 2 and masks[0][0].shape[0] == 2
    clip, actions, states = ReachingDiscs(1, 4, 32)[0]
    assert clip.shape == (3, 4, 32, 32)
    torch.testing.assert_close(states[1:], states[:-1] + actions)


def rotation_matrix(degrees):
    """Takes row vectors seen by a camera turned by this angle back to the robot's axes."""
    angle = torch.tensor(float(degrees)).deg2rad()
    return torch.stack([torch.stack([angle.cos(), -angle.sin()]), torch.stack([angle.sin(), angle.cos()])])


def disc_centre(frame):
    """(x, y) of the disc in [0, 1], from the pixels brighter than the background."""
    weight = frame[..., 0].astype(float) - 40
    grid = (np.arange(len(frame)) + 0.5) / len(frame)
    return np.array([(weight.sum(0) * grid).sum(), (weight.sum(1) * grid).sum()]) / weight.sum()


def test_camera_angle_turns_the_view_only():
    position, move = np.array([0.4, 0.45]), np.array([0.15, 0.05])
    np.testing.assert_array_equal(ReachingDiscs.render(position, 64), ReachingDiscs.render(position, 64, 360.0))
    start, end = (disc_centre(ReachingDiscs.render(p, 64, 70)) for p in (position, position + move))
    seen = end - start
    np.testing.assert_allclose(seen @ rotation_matrix(70).numpy(), move, atol=0.005)
    fixed, turned = ReachingDiscs(4, 4, 32)[1], ReachingDiscs(4, 4, 32, camera_range=90)[1]
    torch.testing.assert_close(fixed[1:], turned[1:])  # same actions and states
    assert not torch.allclose(fixed[0], turned[0])


@pytest.mark.parametrize("degrees", [0, 35, 90, 180, -120])
def test_fit_rotation_recovers_the_camera(degrees):
    rng = torch.Generator().manual_seed(0)
    executed = torch.randn(16, 2, generator=rng)
    inferred = 0.6 * executed @ rotation_matrix(degrees).T + 0.05 * torch.randn(16, 2, generator=rng)
    torch.testing.assert_close(fit_rotation(inferred, executed), rotation_matrix(degrees), atol=0.08, rtol=0)
    mirrored = fit_rotation(executed * torch.tensor([1.0, -1.0]), executed)
    assert torch.linalg.det(mirrored) > 0
