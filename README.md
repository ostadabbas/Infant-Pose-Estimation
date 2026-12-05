# Fine-tuned Domain-adapted Infant Pose (FiDIP)

Code and experiments for the paper:

Xiaofei Huang, Nihang Fu, Shuangjun Liu, Sarah Ostadabbas, "Invariant representation learning for infant pose estimation with small data," in IEEE International Conference on Automatic Face and Gesture Recognition (FG), Dec. 2021.

Contact:

[Xiaofei Huang](mailto:xhuang@ece.neu.edu)

[Sarah Ostadabbas](mailto:ostadabbas@ece.neu.edu)

## Table of Contents
  * [Introduction](#introduction)
  * [What's New](#whats-new-fire) :fire:
  * [Main Results](#main-results)
  * [Environment](#environment)
  * [Quick Start](#quick-start)
  * [Reproducibility](#reproducibility)
  * [Synthetic Infant Data Generation](#synthetic-infant-data-generation)
  * [Citation](#citation)
  * [Acknowledgement](#acknowledgement)

## Introduction
This is the official PyTorch implementation of [*Invariant Representation Learning for Infant Pose Estimation with Small Data*](https://arxiv.org/abs/2010.06100).

The paper proposes a fine-tuned domain-adapted infant pose (FiDIP) estimation model. FiDIP transfers knowledge of adult poses to infant pose estimation, supervised by a domain adaptation technique on our released Synthetic and Real Infant Pose (SyRIP) dataset. Integrated with pose estimation backbones of varying complexity, FiDIP performs consistently better than the fine-tuned versions of those models. One of our best infant pose estimators, built on the state-of-the-art DarkPose model, reaches a mean average precision (mAP) of 93.6.

The implementation of synthetic infant data generation is in [`syn_generation/`](./syn_generation).

## What's New :fire:
  * **2026-11 revision.** These fixes follow a reproduction report by Anna Buchele (see the [reference fork](https://github.com/abuchele/Infant-Pose-Estimation)).
    * **SyRIP v1.1 on Hugging Face:** [omrastogi/Syrip](https://huggingface.co/datasets/omrastogi/Syrip). It fixes the 1000 synthetic training labels shipped in `syrip_for_train.zip`, fixes `test11.jpg`, and removes 4 test images that duplicated training images. See its [CHANGELOG](https://huggingface.co/datasets/omrastogi/Syrip/blob/v1.1/CHANGELOG.md).
    * **Paper recipe is the default training config.** The previous config is kept as `w48_384x288_adam_lr1e-4_infant_legacy.yaml`.
    * **Training fixes.** The domain classifier is now locked during the pose update (as in the paper). New options: `--seed` for deterministic runs, a bounded `confusion` adversarial loss, and no best-epoch selection on the test set by default.
    * **Tooling.** A tested `environment.yml` (Linux and Windows) and SLURM scripts for re-evaluation and retraining.
    * **CPU support.** The tools run without a GPU (`DEVICE auto|cuda|cpu`). `environment-cpu.yml` is the CPU env; `setup_env.py` detects the GPU and creates the matching env.
  * Release of the [expanded SyRIP dataset](https://coe.northeastern.edu/Research/AClab/Expanded_SyRIP/), with an extra 400 real images in the training set. Please contact us for the dataset password.
  * Release of a [new FiDIP model](https://drive.google.com/file/d/1UHQC63mSEL4Vcuenqg9R3OaNP0Wv_6gd/view?usp=drive_link) trained on the expanded SyRIP dataset.

## Main Results
The tables below are the paper's results on **SyRIP v1.0 Test100**.

On SyRIP v1.1 the released DarkPose + FiDIP checkpoint (`hrnet_fidip.pth`) scores as follows:

| Test set | Images | AP | AR |
|---|---|---|---|
| v1.0 Test100 | 100 | 0.936 | 0.946 |
| v1.1 Test100 (deduplicated) | 96 | 0.929 | 0.947 |
| v1.1 Test500 (deduplicated) | 496 | 0.984 | 0.993 |

Retrained with the paper recipe on v1.1 (`slurm/train_paper_recipe.sbatch`, final epoch, mean ± std over seeds 1-3). λ is the domain-adversarial loss weight; λ = 0 is plain fine-tuning with the same recipe.

| λ | v1.1 Test100 AP | AR | v1.1 Test500 AP | AR |
|---|---|---|---|---|
| 0 (fine-tune) | 0.931 ± 0.006 | 0.950 ± 0.004 | 0.983 ± 0.000 | 0.992 ± 0.000 |
| 5e-4 (FiDIP) | 0.925 ± 0.008 | 0.945 ± 0.007 | 0.982 ± 0.001 | 0.991 ± 0.000 |

In these runs the domain-adversarial term gives no gain over fine-tuning; the difference is within seed-to-seed variation. Per-seed numbers: [`results/paper_recipe_v1.1.csv`](results/paper_recipe_v1.1.csv).

#### Performance comparison of three SOTA pose estimation models (SimpleBaseline, DarkPose, Pose-MobileNet) fine-tuned on MINI-RGBD, SyRIP-syn (synthesized data only) and the whole SyRIP set, tested on SyRIP Test100.
| Train Set | Method | Backbone | Input size | AP | AP50 | AP75 | AR | AR50 | AR75 |
|---|---|---|---|---|---|---|---|---|---|
| MINI-RGBD | SimpleBaseline | ResNet-50 | 384x288 | 69.2 | 95.8 | 78.0 | 72.4 | 97.0 | 81.0 |
| SyRIP-syn | SimpleBaseline | ResNet-50 | 384x288 | 85.3 | 97.1 | 91.8 | 87.4 | 98.0 | 93.0 |
| SyRIP | SimpleBaseline | ResNet-50 | 384x288 | **90.1** | 98.5 | 97.2 | 91.6 | 99.0 | 98.0 |
| MINI-RGBD | DarkPose | HRNet-W48 | 384x288 | 85.2 | 98.6 | 95.3 | 87.0 | 99.0 | 96.0 |
| SyRIP-syn | DarkPose | HRNet-W48 | 384x288 | 91.4 | 98.5 | 98.5 | 92.7 | 99.0 | 99.0 |
| SyRIP | DarkPose | HRNet-W48 | 384x288 | **92.7** | 98.5 | 98.5 | 93.9 | 99.0 | 99.0 |
| MINI-RGBD | Pose-MobileNet | MobileNetV2 | 224x224 | 12.3 | 38.1 | 3.8 | 21.6 | 52.0 | 14.0 |
| SyRIP-syn | Pose-MobileNet | MobileNetV2 | 224x224 | 60.3 | 91.1 | 62.7 | 68.4 | 95.0 | 72.0 |
| SyRIP | Pose-MobileNet | MobileNetV2 | 224x224 | **78.9** | 97.2 | 90.6 | 84.2 | 98.0 | 94.0 |

#### Generality of our FiDIP method to three models on SyRIP Test100.
| Method | Backbone | Input size | \# Params | GFLOPs | AP | AP50 | AP75 | AR | AR50 | AR75 |
|---|---|---|---|---|---|---|---|---|---|---|
| SimpleBaseline | ResNet-50 | 384x288 | 32.42M | 20.23 | 82.4 | 98.9 | 92.2 | 83.8 | 99.0 | 93.0 |
| SimpleBaseline + Finetune | ResNet-50 | 384x288 | 32.42M | 20.23 | 90.1 | 98.5 | 97.2 | 91.6 | 99.0 | 98.0 |
| SimpleBaseline + FiDIP | ResNet-50 | 384x288 | 32.42M | 20.23 | **91.1** | 98.5 | 98.5 | 92.6 | 99.0 | 99.0 |
| DarkPose | HRNet-W48 | 384x288 | 60.65M | 32.88 | 88.5 | 98.5 | 98.5 | 90.0 | 99.0 | 99.0 |
| DarkPose + Finetune | HRNet-W48 | 384x288 | 60.65M | 32.88 | 92.7 | 98.5 | 98.5 | 93.9 | 99.0 | 99.0 |
| DarkPose + FiDIP | HRNet-W48 | 384x288 | 60.65M | 32.88 | **93.6** | 98.5 | 98.5 | 94.6 | 99.0 | 99.0 |
| Pose-MobileNet | MobileNetV2 | 224x224 | 3.91M | 0.46 | 46.5 | 85.7 | 45.6 | 56.2 | 89.0 | 59.0 |
| Pose-MobileNet + Finetune | MobileNetV2 | 224x224 | 3.91M | 0.46 | 78.9 | 97.2 | 90.6 | 84.2 | 98.0 | 94.0 |
| Pose-MobileNet + FiDIP | MobileNetV2 | 224x224 | 3.91M | 0.46 | **79.2** | 99.0 | 89.4 | 84.1 | 99.0 | 92.0 |

#### Which test set to report
**Test100 is the main benchmark.** Report v1.1 Test100 (96 images) and state the dataset version.

**Test500 is saturated.** A COCO-pretrained HRNet-W48 with no infant training already reaches 0.980 AP on it, and fine-tuned models score 0.979-0.984. Test500 is therefore useful as a sanity check, not for comparing methods.

## Environment
Python 3.12 and PyTorch 2.3.1. Two builds:

| File | PyTorch | Use |
|---|---|---|
| `environment.yml` | CUDA 12.1 | NVIDIA GPU, driver for CUDA 12.x or newer |
| `environment-cpu.yml` | CPU only | no NVIDIA GPU, or macOS |

`setup_env.py` picks one for you (see [Installation](#installation)). Both create an env named `fidip` and include `huggingface_hub` (the `hf` CLI used for the SyRIP download).

The code picks the device at run time: config `DEVICE auto` (default) uses the GPU if PyTorch sees one, else the CPU. Append `DEVICE cpu` to any command to force the CPU, or `DEVICE cuda` to fail if there is no GPU. Checkpoints load on either device.

* GPU: tested on Windows 11 and Linux (Explorer cluster). Inference and evaluation fit on a 4 GB GPU. Training with the paper recipe (batch 64 at 384x288) needs about 80 GB (A100-80GB or H200).
* CPU: testing works (Test100 takes a few minutes). Training runs, but is far too slow for the paper recipe.

`fidip_env.yml` is the original linux-64 export, kept for reference only.

## Quick Start
### Installation
1. Clone this repo. The cloned directory is called `${POSE_ROOT}` below.
2. Create the environment. From any Python 3 with conda on the PATH:
   ```
   python setup_env.py          # detects an NVIDIA GPU; GPU build if usable, else CPU build
   conda activate fidip
   ```
   `--cpu` / `--gpu` force a build, `--dry-run` only prints the commands. It runs `conda env create` (or `conda env update` if `fidip` exists), then prints the torch version, whether a GPU is visible, and the `hf` version.

   Or by hand: `conda env create -f environment.yml` (GPU) or `conda env create -f environment-cpu.yml` (CPU).

   Already have a `fidip` env without `hf`? Run `pip install huggingface_hub==0.36.2` inside it.
3. Optional: build the compiled NMS extensions (Linux with `nvcc`):
   ```
   cd ${POSE_ROOT}/lib
   make
   ```
   SyRIP evaluation only uses the pure-Python OKS NMS, so this step can be skipped.

### Download pretrained models
1. Download the DarkPose pretrained models from [TGA_models](https://drive.google.com/drive/folders/14kAA1zXuKODYgrRiQmKnVcipbY7RedVV). Only `coco/w48_384×288.pth` is needed. **Rename it to `w48_384x288.pth`** (ASCII `x`; the Drive name uses a multiplication sign).
2. Download our FiDIP pretrained models from [FiDIP_models](https://drive.google.com/drive/folders/108P-1SnTqaj3xNtjYZ1o7T8z6UvUYuiC?usp=sharing).

Put the files under `${POSE_ROOT}/models` like this:

   ```
   ${POSE_ROOT}
    `-- models
        |-- hrnet_fidip.pth
        |-- mobile_fidip.pth
        `-- coco
            `-- w48_384x288.pth
   ```

### Data preparation (SyRIP v1.1)
1. Download SyRIP v1.1 from [Hugging Face](https://huggingface.co/datasets/omrastogi/Syrip) into `data/syrip` and extract the image archives:
   ```
   hf download omrastogi/Syrip --repo-type dataset --revision v1.1 --local-dir data/syrip
   cd data/syrip/images
   tar -xf train_infant.tar
   tar -xf validate_infant.tar
   tar -xf validate500_infant.tar
   ```
   This is enough for testing.
2. **Training only:** FiDIP also needs the domain-classifier pre-training split `train_pre_infant` (2029 COCO + 2028 SURREAL adult images), which is not on Hugging Face. From [`syrip_for_train.zip`](https://coe.northeastern.edu/Research/AClab/SyRIP/), copy `images/train_pre_infant/` and `annotations/person_keypoints_train_pre_infant.json` into `data/syrip`. **Take nothing else from that zip**: its synthetic training labels and `test11.jpg` are wrong.

Result:
```
${POSE_ROOT}/data/syrip
|-- annotations
|   |-- person_keypoints_train_infant.json        200 real + 1000 synthetic
|   |-- person_keypoints_train_pre_infant.json    domain-classifier pre-training (step 2)
|   |-- person_keypoints_validate_infant.json     Test100 (96 images, main benchmark)
|   `-- person_keypoints_validate500_infant.json  Test500 (496 images)
|-- images
|   |-- train_infant/  train_pre_infant/  validate_infant/  validate500_infant/
`-- README.md  CHANGELOG.md  MANIFEST.md5  dedup_report.json  build_info.json  LICENSE
```

### Test the released FiDIP model
On Test100:
```
python tools/test_adaptive_model.py \
    --cfg experiments/coco/hrnet/w48_384x288_adam_lr1e-3_infant.yaml \
    TEST.MODEL_FILE models/hrnet_fidip.pth TEST.USE_GT_BBOX True
```
Add `DATASET.TEST_SET validate500_infant` to evaluate on Test500 instead. The log says which device is used (`=> device: cuda ...` or `=> device: cpu ...`).

### Training on SyRIP
The default config is the paper recipe:
* COCO DarkPose HRNet-W48 initialization (all layers);
* domain-classifier pre-training for 1 epoch at batch 128;
* 100 epochs at batch 64;
* Adam with LR 1e-3, decayed ×0.1 at epochs 70 and 90;
* λ = 5e-4.

```
python tools/train_adaptive_model_hrnet.py \
    --cfg experiments/coco/hrnet/w48_384x288_adam_lr1e-3_infant.yaml --seed 1
```
Useful overrides (append to the command):
* `TRAIN.LAMBDA 0`: plain fine-tuning (no adversarial term).
* `TRAIN.ADV_LOSS confusion`: bounded domain-confusion loss, `+λ·BCE(D(f), 0.5)`, instead of the original `-λ·BCE(D(f), domain)`.
* `TRAIN.SAVE_BEST_ON_TEST True`: also write `model_best.pth`. By default only `final_state.pth` (last epoch) is saved. The per-epoch scores in the log are computed on the test set, so use them for monitoring only.

The config shipped before 2026-11 is `experiments/coco/hrnet/w48_384x288_adam_lr1e-4_infant_legacy.yaml`. It used LR 1e-4, batch 20, 20 epochs, λ = 0, and no COCO initialization unless overridden.

## Reproducibility
* `--seed N` seeds Python, NumPy and torch (including DataLoader workers) and switches PyTorch to deterministic algorithms. A run is then repeatable on the same hardware and software.
* `slurm/eval_released_test100_dedup.sbatch` re-evaluates `hrnet_fidip.pth` on v1.1 Test100 and Test500.
* `slurm/train_paper_recipe.sbatch` retrains with the paper recipe as a 6-task array: seeds 1-3 × λ ∈ {0, 5e-4}. Each task evaluates its `final_state.pth` and writes `runs/paper_recipe/<run>/result.txt`.

Check the partition, GPU type and module lines marked `CHECK` before submitting. Then run `mkdir -p slurm_logs && sbatch slurm/<script>.sbatch`.

## Synthetic Infant Data Generation
Please follow the [README.md](./syn_generation/README.md) in the folder `syn_generation`.

## Citation

If you use our code or models in your research, please cite:

```
@inproceedings{huang2021infant,
  title={Invariant Representation Learning for Infant Pose Estimation with Small Data},
  author={Huang, Xiaofei and Fu, Nihang and Liu, Shuangjun and Ostadabbas, Sarah},
  booktitle={IEEE International Conference on Automatic Face and Gesture Recognition (FG), 2021},
  month     = {December},
  year      = {2021}
}
```

## Acknowledgement
Thanks to the open-source DarkPose:
* [Distribution-Aware Coordinate Representation for Human Pose Estimation, Feng Zhang, Xiatian Zhu, Hanbin Dai, Mao Ye, Ce Zhu](https://github.com/ilovepose/DarkPose)

Thanks to the SURREAL dataset:
* [Learning from Synthetic Humans, Gül Varol, Javier Romero, Xavier Martin, Naureen Mahmood, Michael J. Black, Ivan Laptev and Cordelia Schmid](https://github.com/gulvarol/surreal)

Thanks to Anna Buchele for the reproduction study that led to the 2026-11 revision ([reference fork](https://github.com/abuchele/Infant-Pose-Estimation)).

## License
* This code is for non-commercial purposes only.
* For further inquiries, please contact the Augmented Cognition Lab at Northeastern University: https://ostadabbas.sites.northeastern.edu/
