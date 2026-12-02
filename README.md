<h1 align="center">🚀 LeanWAM: Lean Imagination for Efficient World Action Model Training</h1>


<p align="center">
  <a href="https://arxiv.org/abs/2612.02077"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://lexie-yu.github.io/LeanWAM_project_page/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/roseannelexie/LeanWAM"><img src="https://img.shields.io/badge/Checkpoints-Hugging%20Face-ffd21e?logo=huggingface" alt="Checkpoints"></a>
</p>


https://github.com/user-attachments/assets/d31363af-80e4-4af9-beac-9b4e1db8af52


> **LeanWAM: Lean Imagination for Efficient World Action Model Training**
> <br>
> [Ruonan Yu](https://scholar.google.com/citations?user=UHP95egAAAAJ&hl=en)<sup>1</sup>, Junyi Hu<sup>2</sup>, [Zigeng Chen](https://czg1225.github.io/chenzigeng99/)<sup>1</sup>, [Zhenxiong Tan](https://scholar.google.com/citations?user=HP9Be6UAAAAJ&hl=en)<sup>1</sup>, Heshuai Li<sup>2</sup>, 
> <br>
> [Weihao Yu](https://weihaoyu.com/)<sup>2</sup>, [Songhua Liu](https://huage001.github.io/)<sup>3*</sup>, [Xinchao Wang](https://sites.google.com/site/sitexinchaowang/)<sup>1*</sup>
> <br>
> <sup>1</sup>[xML Lab](https://sites.google.com/view/xml-nus), National University of Singapore; <sup>2</sup>Peking University; <sup>3</sup>Shanghai Jiao Tong University
> <br>
><sup>*</sup>Corresponding authors
> <br>


World action models typically leverage pretrained video generation backbones to couple robot action prediction with future visual dynamics modeling, enabling policies to anticipate how the environment may evolve. Although WAMs differ in how predicted futures are used at inference, future visual prediction remains a common training objective that encourages the model to learn how the scene may evolve from the current observation. We argue that, since scene evolution is inferred from the current observation and the observation stream is already updated throughout the video backbone to support action prediction, future tokens can leverage its progressively refined representations through attention to predict future frames without being updated at every layer. However, existing WAMs largely inherit full-depth future-token processing from pretrained video generators, incurring substantial training cost. Building on this insight, we introduce LeanWAM, an efficient imagination framework that employs boundary-anchored sparse depth routing to enable asymmetric computation within a shared backbone. LeanWAM preserves the original video prediction objective and supervision while substantially reducing training cost. Experiments across three action-future coupling schemes, including joint prediction, inverse-dynamics modeling, and representation-only designs, on LIBERO, RoboTwin 2.0, and real-world robotic manipulation tasks show that LeanWAM can reduce the computational cost of training by up to 2.04x while improving task success.

<p align="center">
  <img src="figures/method.png" width="100%" alt="Full-depth WAM compared with LeanWAM sparse depth routing">
</p>
<p align="center"><em>Full-depth WAM (left) and LeanWAM (right). With <i>L</i> = 30 layers and <i>K</i> = 5 kept layers, the future tokens are updated in layers 0, 1, 27, 28 and 29.</em></p>

<p align="center">
  <img src="figures/efficiency.png" width="100%" alt="Training compute per step, training time per step and peak GPU memory, full depth compared with LeanWAM">
</p>
<p align="center"><em>Training compute per step, training time per step and peak GPU memory on LIBERO and RoboTwin 2.0. Full depth and LeanWAM are measured with the same batch size and the same data pipeline (the <a href="#faster-data-pipeline-and-latent-cache">faster pipeline</a> of this repository), so the reductions come from the routing alone.</em></p>

This repository supports three WAM paradigms:

| Paradigm | Model config | LIBERO task | RoboTwin 2.0 task |
| --- | --- | --- | --- |
| Representation-Only | `leanwam` | `libero_leanwam_2cam224_1e-4` | `robotwin_leanwam_3cam_384_1e-4` |
| Joint | `leanwam_joint` | `libero_leanwam_joint_2cam224_1e-4` | `robotwin_leanwam_joint_3cam_384_1e-4` |
| IDM | `leanwam_idm` | `libero_leanwam_idm_2cam224_1e-4` | `robotwin_leanwam_idm_3cam_384_1e-4` |

## Contents

- [What Is in This Repository](#what-is-in-this-repository)
- [Environment Setup](#environment-setup)
- [Model Preparation](#model-preparation)
- [Datasets](#datasets)
- [Released Checkpoints](#released-checkpoints)
- [Evaluation](#evaluation)
- [Training](#training)
- [Faster Data Pipeline and Latent Cache](#faster-data-pipeline-and-latent-cache)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## What Is in This Repository

The files that implement LeanWAM and the faster data pipeline:

| Path | Content |
| --- | --- |
| `src/fastwam/models/wan22/mot.py` | Backbone with sparse depth routing: `set_future_frame_kept_layers` sets the kept layers, and `forward_joint_core` updates the future tokens only in these layers. |
| `src/fastwam/models/wan22/leanwam.py` | LeanWAM in the Representation-Only paradigm. |
| `src/fastwam/models/wan22/leanwam_joint.py` | LeanWAM in the Joint paradigm. |
| `src/fastwam/models/wan22/leanwam_idm.py` | LeanWAM in the IDM paradigm. |
| `src/fastwam/runtime.py` | Model factories `create_leanwam`, `create_leanwam_joint` and `create_leanwam_idm`. |
| `configs/model/leanwam*.yaml` | Model configs. The kept layers are set by `future_frame_kept_layers` (default `[0, 1, 27, 28, 29]`). |
| `configs/task/*leanwam*.yaml` | Training configs for the three paradigms on LIBERO and RoboTwin 2.0. |
| `src/fastwam/datasets/` | Faster video decoding and the VAE latent cache (see [below](#faster-data-pipeline-and-latent-cache)). |
| `scripts/precompute_video_latents.py` and `scripts/latent_cache_status.py` | Build a latent cache and show its progress. |
| `scripts/verify_data_pipeline.py` and `scripts/verify_video_latent_cache.py` | Check the faster decoding and a latent cache against the original pipeline. |

Setting `model.future_frame_kept_layers=null` runs the full-depth model, so the full-depth baselines can be trained with the same code.

## Environment Setup

```bash
conda create -n leanwam python=3.10 -y
conda activate leanwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Model Preparation

This step is required before both training and evaluation.

Step 1: set the directory of the Wan2.2 model (optional, default `./checkpoints`):

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
```

Step 2: generate the initial weights of the action expert, interpolated from the Wan2.2 DiT:

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/leanwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

## Datasets

We use the preprocessed LIBERO and RoboTwin 2.0 datasets released by Fast-WAM.

**LIBERO** ([download](https://huggingface.co/datasets/yuanty/LIBERO-fastwam)):

```bash
mkdir -p data/libero_mujoco3.3.2
cd data/libero_mujoco3.3.2
# after downloading the 4 tar.gz files
for f in *.tar.gz; do tar -xzf "$f"; done
```

```text
data/libero_mujoco3.3.2/
├── libero_10_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
└── libero_spatial_no_noops_lerobot/
```

**RoboTwin 2.0** ([download](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam)):

```bash
mkdir -p data/robotwin2.0
cd data/robotwin2.0
# after downloading all robotwin2.0.tar.gz.part-* files
cat robotwin2.0.tar.gz.part-* | tar -xzf -
```

```text
data/robotwin2.0/
├── dataset_stats.json
└── robotwin2.0/
    ├── data/
    ├── meta/
    └── videos/
```

## Released Checkpoints

The checkpoints and their dataset statistics are available on [Hugging Face](https://huggingface.co/roseannelexie/LeanWAM).

| Benchmark | Paradigm | Checkpoint | Success rate (%) |
| --- | --- | --- | --- |
| LIBERO | Representation-Only | `libero_leanwam_rep_only_2cam224.pt` | 97.8 |
| LIBERO | Joint | `libero_leanwam_joint_2cam224.pt` | 98.5 |
| LIBERO | IDM | `libero_leanwam_idm_2cam224.pt` | 98.7 |
| RoboTwin 2.0 | Representation-Only | `robotwin_leanwam_rep_only_3cam_384.pt` | 93.38 / 93.20 |
| RoboTwin 2.0 | Joint | `robotwin_leanwam_joint_3cam_384.pt` | 92.02 / 92.36 |
| RoboTwin 2.0 | IDM | `robotwin_leanwam_idm_3cam_384.pt` | 92.16 / 91.90 |

LIBERO: average over the four suites. RoboTwin 2.0: clean / randomized.

Each checkpoint `<name>.pt` comes with `<name>_dataset_stats.json`.

```bash
pip install -U huggingface_hub
huggingface-cli download roseannelexie/LeanWAM --local-dir ./checkpoints/leanwam_release
```

## Evaluation

**LIBERO.** Install the official [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) environment, then `pip install mujoco==3.3.2`.

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_leanwam_2cam224_1e-4 \
  ckpt=./checkpoints/leanwam_release/libero_leanwam_rep_only_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/leanwam_release/libero_leanwam_rep_only_2cam224_dataset_stats.json \
  MULTIRUN.num_gpus=8
```

**RoboTwin 2.0.** The evaluation code is in `third_party/RoboTwin`. Follow the official [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) instructions to install the simulator environment and download the assets; `task_config/` and the asset download script are not included in `third_party/RoboTwin` and should be taken from the official repository at the commit given in `third_party/RoboTwin/README.vendor.md`. Our results were obtained with the versions below. The simulator version matters for reproducing them, so keep `sapien==3.0.0b1` in particular.

| Package | Version |
| --- | --- |
| **sapien** | **3.0.0b1** |
| mplib | 0.2.1 |
| CuRobo | v0.7.5 |
| open3d / toppra / warp-lang | 0.19.0 / 0.6.8 / 1.12.1 |
| numpy | 1.26.4 |
| torch / torchvision | 2.7.1+cu128 / 0.22.1 |
| Python | 3.10 |

Then link the policy:

```bash
ln -sfn "$(pwd)/experiments/robotwin/fastwam_policy" "$(pwd)/third_party/RoboTwin/policy/fastwam_policy"
```

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_leanwam_3cam_384_1e-4 \
  ckpt=./checkpoints/leanwam_release/robotwin_leanwam_rep_only_3cam_384.pt \
  EVALUATION.dataset_stats_path=./checkpoints/leanwam_release/robotwin_leanwam_rep_only_3cam_384_dataset_stats.json \
  MULTIRUN.num_gpus=8
```

Use the task config and the checkpoint of the same paradigm. `MULTIRUN.num_gpus` sets the number of GPUs used for evaluation. As in Fast-WAM, RoboTwin 2.0 is evaluated with unseen instructions.

To evaluate your own checkpoint, pass its path as `ckpt`. The dataset statistics are written to `runs/{task}/{run_id}/dataset_stats.json` during training.

## Training

**1. Precompute the text embeddings** (once per dataset):

```bash
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=libero_leanwam_2cam224_1e-4
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=robotwin_leanwam_3cam_384_1e-4
```

**2. (Optional) Build a latent cache**, see [below](#faster-data-pipeline-and-latent-cache).

**3. Train.** The first argument is the number of GPUs.

```bash
# LIBERO: global batch size 128 = 4 GPUs x 16 x 2 accumulation steps
bash scripts/train_zero1.sh 4 task=libero_leanwam_2cam224_1e-4 gradient_accumulation_steps=2

# RoboTwin 2.0: global batch size 1024 = 8 GPUs x 16 x 8 accumulation steps
bash scripts/train_zero1.sh 8 task=robotwin_leanwam_3cam_384_1e-4 gradient_accumulation_steps=8
```

Replace the task name to train the Joint or IDM paradigm. With a different number of GPUs, change `gradient_accumulation_steps` so that the global batch size stays the same. To train the full-depth model, add `model.future_frame_kept_layers=null`.

Checkpoints are saved to `runs/{task}/{run_id}/checkpoints/`.

## Faster Data Pipeline and Latent Cache

Both are independent of the method and apply to the full-depth model as well. Neither changes the training samples. The training cost that we report for the full-depth model is measured with this pipeline too.

**Faster video decoding (on by default).** Two options in `configs/data/*.yaml`:

| Option | Effect |
| --- | --- |
| `presample_images: true` | Decode, convert and resize only the frames the model uses, not the whole frame window. |
| `video_backend: pyav_seek:1` | Seek to the keyframe before each needed frame and decode only the frames around it. |

Setting both to `null` restores the original pipeline. To check that both pipelines return identical samples:

```bash
python scripts/verify_data_pipeline.py task=libero_leanwam_2cam224_1e-4 +VERIFY.samples=60 +VERIFY.backend=pyav_seek:1
```

**Latent cache.** The VAE is frozen, so the video latents of every training sample can be encoded once and reused. With a cache, training reads the latents and skips both the video decoding and the VAE encoder in every step.

```bash
# 1. Build the cache. The command is resumable: re-run it until it prints "CACHE COMPLETE".
torchrun --standalone --nproc_per_node=4 scripts/precompute_video_latents.py \
  task=libero_leanwam_2cam224_1e-4 +PRECOMPUTE.out=<cache_root>/libero_2cam224

# 2. Check the progress at any time.
python scripts/latent_cache_status.py <cache_root>/libero_2cam224

# 3. (Optional) Compare the cache with fresh encodes. Expect "VERIFY PASS".
python scripts/verify_video_latent_cache.py task=libero_leanwam_2cam224_1e-4 \
  +VERIFY.cache=<cache_root>/libero_2cam224 +VERIFY.samples=2048

# 4. Train with the cache.
bash scripts/train_zero1.sh 4 task=libero_leanwam_2cam224_1e-4 gradient_accumulation_steps=2 \
  data.train.latent_cache_dir=<cache_root>/libero_2cam224
```

Notes:

- One cache serves every task that uses the same data config, so the three paradigms on one benchmark share a cache.
- The cache stores bf16 latents: about 31 GB for LIBERO and about 830 GB for RoboTwin 2.0.
- The GPU model and the torch, CUDA and cuDNN versions are recorded in the cache and checked when training opens it. `data.train.latent_cache_env_check` (`error`, `warn` or `off`) controls this check.
- `data.train.latent_cache_audit=true` re-encodes every training batch and compares it with the cache. Use it only for checking, since it removes the benefit of the cache.
- The evaluation during training still decodes its own sample.

## Acknowledgements

This repository is built on [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), and the video backbone is [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). The RoboTwin evaluation code is adapted from the official [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) repository. We thank the authors for releasing their code and models.

## Citation

```bibtex
@misc{yu2026leanwamleanimaginationefficient,
      title={LeanWAM: Lean Imagination for Efficient World Action Model Training}, 
      author={Ruonan Yu and Junyi Hu and Zigeng Chen and Zhenxiong Tan and Heshuai Li and Weihao Yu and Songhua Liu and Xinchao Wang},
      year={2026},
      eprint={2612.02077},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.02077}, 
}
```
