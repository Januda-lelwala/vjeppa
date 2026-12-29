# V-JEPA 2 in PyTorch

A compact implementation of [V-JEPA 2](https://arxiv.org/abs/2506.09985): self-supervised video
pretraining, an attentive probe for frozen features, and the action-conditioned world model
(V-JEPA 2-AC) with goal-image planning. Parameter names match
[Meta's code](https://github.com/facebookresearch/vjepa2), so its checkpoint format can be loaded.

## Try it

`modal_app.py` runs any project command on a [Modal](https://modal.com) GPU, so nothing heavy runs
on your machine. The tiny configs use synthetic data. Run them in this order, because the last two
use the encoder trained by the first.

```bash
.venv/bin/modal run modal_app.py "python train.py --config configs/tiny_synthetic.yaml"
```
```bash
.venv/bin/modal run modal_app.py "python eval_probe.py --config configs/tiny_probe.yaml"
```
```bash
.venv/bin/modal run modal_app.py "python train_ac.py --config configs/tiny_ac.yaml"
```

Several quoted commands run in parallel. Everything written to `runs/` is kept in the
`vjepa2-runs` Modal volume. Jobs use one A10 and stop after an hour; change both in
`modal_app.py`. The same Python commands also work directly on any machine with
`requirements.txt` installed.

Any config value can be overridden, for example `optim.lr=1e-4 data.batch_size=8`. Training
resumes from `output_dir/latest.pt` if it exists, so change `output_dir` or delete that file to
start again. Run the tests with `.venv/bin/modal run modal_app.py "python -m pytest tests"`.

The synthetic data checks that the code works, not how good the method is. An untrained encoder
also scores close to 100% on the full probe, and with only 64 labelled clips it beats the
pretrained one (67-84% against 19-21% over three seeds). Judge pretraining on real video.

## Train on your own videos

Write a text file with one `path label` per line (the label is optional for pretraining), then:

```bash
torchrun --nproc_per_node=8 train.py --config configs/vitl16_256.yaml data.list_file=videos.txt
```

`configs/vitl16_256.yaml` follows Meta's ViT-L recipe, which used 128 GPUs. Reduce the learning
rates for smaller global batches.

For the world model, set `data.folder` to a folder of `.npz` files containing `frames`
(uint8 `[T, H, W, 3]`), `states` (`[T, 7]`) and optionally `actions` (`[T - 1, 7]`).

## Use Meta's weights

```python
from vjepa2 import Predictor, build_encoder, load_official_checkpoint

encoder = build_encoder("vit_large")
predictor = Predictor((16, 16), encoder.embed_dim, num_mask_tokens=10)
load_official_checkpoint("vitl.pt", encoder, predictor)
features = encoder(video)  # normalised [B, 3, T, 256, 256] -> [B, T/2 * 256, 1024]
```

Download the [ViT-L checkpoint](https://dl.fbaipublicfiles.com/vjepa2/vitl.pt) (5.1 GB); links to the
others are in Meta's repository. On Modal it is already at `runs/official/vitl.pt`. ViT-L has been
checked against Meta's code with these weights; the larger models have not. This covers the V-JEPA 2 models, not
V-JEPA 2.1, which has a different architecture.

## Turned cameras

The world model is never told where the camera is, so a turned camera makes it plan in the wrong
direction. `eval_camera.py` tests a correction suggested in appendix B.4 of the paper: make a few
random moves, fit the rotation between the moves the model infers and the real ones
(`planning.fit_rotation`), and rotate later actions by it. No retraining is needed.

```bash
.venv/bin/modal run modal_app.py "python eval_camera.py runs/tiny_ac/latest.pt"
```

Over 12 tiny models (three seeds each, trained with a fixed or a varied camera, with or without the
robot state), eight random moves located the camera with an average error of 1.3 degrees. With the
camera turned by 90 degrees or more, the planner reached none of the nearby goals before the
correction and all of them after it. Distant goals are often missed even with an unturned camera.
Here a turned camera is an exact rotation of a flat scene, so this checks the method, not whether it
works on real robots. `data.camera_range` trains with varied cameras, `use_state=false` without the
robot state.

`experiments/droid_camera.py` runs the same test with Meta's released V-JEPA 2-AC on 72 real DROID
episodes. Meta trained it on left-hand cameras only. On right-hand cameras its average direction
error was 71 degrees, against 19 on the left. A rotation fitted on eight moves cut that to 47, and
one rotation shared by all right-hand cameras did as well (46). Even the rotation fitted on the
scored moves leaves 42, so a rotation alone is not enough. On left-hand cameras the fix made things
slightly worse. This uses recorded moves; no robot acted on the plans.

With `--mirror`, the images, robot state and wrist rotation are mirrored left to right, and the
inferred sideways move is flipped back. That cut the right-hand error from 71 to 25 degrees with no
fitting or retraining. Mirroring the left-hand cameras instead raised their error to 76. The first
eight moves are enough to tell whether to mirror in 98% of cases.

```bash
.venv/bin/modal run experiments/droid_camera.py --stage prepare  # once
.venv/bin/modal run experiments/droid_camera.py --stage main
.venv/bin/modal run experiments/droid_camera.py --stage main --mirror  # after the main test
```

## How it works

1. `masks.py` hides large space-time blocks of each clip.
2. The encoder sees only the visible tokens. The predictor fills in features for the hidden ones.
3. The targets come from an exponential moving average of the encoder that sees the whole clip. The
   loss is the L1 distance to its layer-normalised features.
4. For V-JEPA 2-AC, the encoder is frozen. A causal predictor maps past frames, robot states and
   actions to the next frame's features. `planning.py` searches for actions whose predicted
   features are closest to those of a goal image.

`feature_std` in the training log shows whether the encoder is collapsing: it should stay well
above zero.

## Not included

- The high-resolution fine-tuning stage and progressive-resolution schedule.
- Evaluations other than classification, such as action anticipation and video question answering.
- Camera extrinsics as a world-model input (optional in Meta's code and off by default).
- Weighted mixing of several datasets.
