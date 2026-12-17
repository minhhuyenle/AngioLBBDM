# AngioLBBDM: Depth-aware virtual staining of angiogenic microvasculature

Official code for **"Latent Brownian bridge diffusion for depth-aware virtual staining of angiogenic microvasculature in microphysiological systems"**

Jungseub Lee\*, Minh Huyen Le\*, Yoojin Chung, Huy Hieu Pham, Noo Li Jeon (\*equal contribution)

> [!WARNING]
> **Code release in progress.** The `model/BrownianBridge/` package (Brownian bridge models and the denoising U-Net) and the `datasets/` package (paired data loaders) have not been uploaded yet, so training and inference will not run until they are added. Pretrained weights and the dataset will be released on publication.

## Overview

AngioLBBDM translates a **single label-free brightfield (BF) image** of angiogenic sprouts grown in a microphysiological system (MPS) into a **depth-encoded fluorescence image**, in which each vessel's axial position is encoded as color. Because depth is carried in color, the predicted network can be separated into top and bottom layers before skeletonization, so vessels that cross at different depths are no longer counted as junctions.

The model is a latent Brownian bridge diffusion model (LBBDM) built on [BBDM](https://github.com/xuekt98/BBDM):

- **Latent space.** BF and fluorescence images (256 × 256) are encoded into a 64 × 64 × 3 latent space by a frozen VQGAN (VQ-f4), pretrained and then further trained on our BF and fluorescence images.
- **Brownian bridge.** A Brownian bridge links the fluorescence latent `z_0` to the brightfield latent `z_T`; a U-Net conditioned on `z_T` learns to reverse it.
- **Hybrid loss.** An L1 noise-prediction loss in latent space plus an **SSIM loss on the decoded image** (`model_type: LBBDM_PL`), which improves recovery of thin sprouts and junctions.
- **Two-stage training.** Pretraining on mixed-quality BF images, then fine-tuning on high-quality images only.

The same code also supports standard single-color virtual staining.

## Repository structure

```
AngioLBBDM/
├── main.py                     # entry point for training and sampling
├── configs/
│   └── Template-LBBDM-f4-pixelloss.yaml   # LBBDM + SSIM loss, VQ-f4 latent
├── shell/Template-shell.sh     # example commands
├── runners/                    # training loop, EMA, checkpointing, sampling
├── model/
│   ├── BrownianBridge/         # Brownian bridge models + U-Net   (not yet uploaded)
│   └── VQGAN/                  # VQGAN autoencoder (from taming-transformers)
├── datasets/                   # paired dataset loaders           (not yet uploaded)
├── test.py                     # preprocessing helper: percentile normalization of fluorescence targets
├── Register.py, utils.py       # runner/dataset registry and config helpers
├── requirements.txt
└── environment.yml
```

## Installation

The code was developed with Python 3.9, PyTorch 1.12.1 and CUDA on Linux.

```bash
git clone https://github.com/minhhuyenle/AngioLBBDM.git
cd AngioLBBDM

conda create -n angiolbbdm python=3.9 -y
conda activate angiolbbdm

# Install the PyTorch 1.12.1 build that matches your CUDA version first, e.g. CUDA 11.3:
pip install torch==1.12.1 torchvision==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

`environment.yml` is also provided, but it pins Linux-specific builds and uses mirror channels; the `pip` route above is more portable.

## Data preparation

Paired images go in `A/` (brightfield input) and `B/` (fluorescence target), with the same filename in both folders:

```
<dataset_path>/
├── train/
│   ├── A/    # brightfield (condition)
│   └── B/    # depth-encoded fluorescence (ground truth)
├── val/
│   ├── A/
│   └── B/
└── test/
    ├── A/
    └── B/
```

Then set the dataset in the config:

```yaml
data:
  dataset_name: 'angio_depth'        # used to name the results folder
  dataset_type: 'custom_aligned'
  dataset_config:
    dataset_path: '/path/to/dataset'
    image_size: 256
```

How the data in the paper was built:

- **Input:** a single BF focal plane (the third z-slice from the bottom), not a projection.
- **Target:** 8 of 11 confocal z-slices (10 µm apart, ~100 µm total), color-coded by depth with the FIJI [ZstackDepthColorCode](https://github.com/UU-cellbiology/ZstackDepthColorCode) plugin and merged by maximum-intensity projection.
- **Patches:** 512 × 512 and 768 × 768 crops (the latter resized to 512 × 512), resized to 256 × 256 when loaded. Training pairs were horizontally flipped offline, and the config also enables horizontal flipping during training (`data.dataset_config.flip: True`). Train, validation, and test sets come from separate devices.

The paired BF/fluorescence dataset will be released on publication.

## VQGAN checkpoint

LBBDM runs on a frozen VQ-f4 autoencoder. Set its path in the config:

```yaml
model:
  VQGAN:
    params:
      ckpt_path: 'results/VQGAN/vqgan.ckpt'
```

We started from the VQ-f4 checkpoint released with Latent Diffusion ([vq-f4.zip](https://ommer-lab.com/files/latent-diffusion/vq-f4.zip)) and further trained it on our BF and fluorescence images.
<!-- TODO: add link to the fine-tuned VQGAN checkpoint -->

## Training

Training uses two stages. Results are written to `results/<dataset_name>/<model_name>/` (`checkpoint/`, `log/`, `image/`, `samples/`).

**Stage 1: pretrain on mixed-quality brightfield data**

```bash
python3 main.py --config configs/Template-LBBDM-f4-pixelloss.yaml \
    --train --sample_at_start --save_top --gpu_ids 0
```

**Stage 2: fine-tune on high-quality images only.** Copy the config, point `dataset_path` to the high-quality set, change `model_name` so results go to a new folder, and resume from the Stage 1 weights:

```bash
python3 main.py --config configs/LBBDM-stage2.yaml \
    --train --save_top --gpu_ids 0 \
    --resume_model results/<dataset_name>/LBBDM-f4-PL/checkpoint/last_model.pth
```

To continue an interrupted run, pass both `--resume_model .../last_model.pth` and `--resume_optim .../last_optim_sche.pth`. For multi-GPU training (DDP), list the GPUs, e.g. `--gpu_ids 0,1`.

### Settings used in the paper

| Setting | Value | Config key |
|---|---|---|
| Latent space | VQ-f4, 3 channels, 64 × 64 | `model.VQGAN.params` |
| Diffusion steps | 1000 for training, 200 for sampling (linear) | `model.BB.params.num_timesteps`, `sample_step`, `sample_type` |
| Loss | L1 noise prediction + SSIM on decoded image | `model.model_type: LBBDM_PL`, `model.BB.params.loss_type` |
| U-Net | 128 base channels, multipliers (1, 4, 8), attention at 32/16/8 | `model.BB.params.UNetParams` |
| Optimizer | Adam, lr 1e-4, β1 = 0.9, no weight decay | `model.BB.optimizer` |
| LR schedule | ReduceLROnPlateau, factor 0.5, patience 3000, min 5e-7 | `model.BB.lr_scheduler` |
| EMA | decay 0.995, from step 30,000 | `model.EMA` |
| Batch | batch size 8, gradient accumulation 4 | `data.train.batch_size`, `training.accumulate_grad_batches` |
| Augmentation | horizontal flip during training | `data.dataset_config.flip` |
| Epochs | 500 | `training.n_epochs` or `--max_epoch` |

<!-- TODO: document the config key for the SSIM loss weight (lambda) once model/BrownianBridge is uploaded -->

## Inference

```bash
python3 main.py --config configs/Template-LBBDM-f4-pixelloss.yaml \
    --sample_to_eval --gpu_ids 0 \
    --resume_model path/to/model.pth
```

Outputs are saved to `results/<dataset_name>/<model_name>/sample_to_eval/`:

```
sample_to_eval/
├── condition/       # brightfield inputs
├── ground_truth/    # fluorescence targets
└── 200/             # predictions (folder named after sample_step)
```

- `testing.sample_num` sets how many samples are drawn per image (template: 5). With more than one, each image gets its own folder with `output_0.png`, `output_1.png`, …; set it to `1` for a single prediction per image. Use `-s/--seed` to change the random seed.
- The test loader uses `drop_last=True`, so images that do not fill the last batch are skipped. Set `data.test.batch_size` to a divisor of the test-set size (for example `4` for 228 images) to evaluate every image.

## Downstream analysis

Layer separation, skeletonization, tangent-guided gap bridging, and morphometrics (vessel area, length, junctions, endpoints) are not part of this repository. Vessel quantification in the paper was based on the iMAP Analyzer.
<!-- TODO: link the iMAP Analyzer / layer-separation code if released -->

## Citation

If you use this code, please cite:

```bibtex
@article{lee2026angiolbbdm,
  title   = {Latent Brownian bridge diffusion for depth-aware virtual staining of angiogenic microvasculature in microphysiological systems},
  author  = {Lee, Jungseub and Le, Minh Huyen and Chung, Yoojin and Pham, Huy Hieu and Jeon, Noo Li},
  year    = {2026}
}
```
<!-- TODO: update journal, volume and DOI on publication -->

This code builds on BBDM; please also cite:

```bibtex
@inproceedings{li2023bbdm,
  title     = {BBDM: Image-to-image translation with Brownian bridge diffusion models},
  author    = {Li, Bo and Xue, Kaitao and Liu, Bin and Lai, Yu-Kun},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {1952--1961},
  year      = {2023}
}
```

## Acknowledgements

This implementation is based on [BBDM](https://github.com/xuekt98/BBDM), [Latent Diffusion](https://github.com/CompVis/latent-diffusion), and [taming-transformers (VQGAN)](https://github.com/CompVis/taming-transformers).

## License

MIT License; see [LICENSE](LICENSE). Portions of the code are derived from BBDM (© 2023 xuekt98).
