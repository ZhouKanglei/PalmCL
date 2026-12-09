# PalmCL

Benchmark code for **Structure-Aware Stability–Plasticity Allocation for Continual Hand Pose Estimation**.

Hand pose estimators deployed in mixed reality must keep learning from new users, poses, and environments without
forgetting what they already handle. This repository provides a continual hand pose estimation benchmark in which
every task introduces an unseen user, together with sequential fine-tuning, joint training, and 11 continual learning
baselines on a shared HandDAGT backbone.

> **The implementation of PalmCL will be released upon acceptance of the paper.**

## Setup

```bash
conda create -n palmcl python=3.10 -y && conda activate palmcl
pip install torch torchvision                     # any CUDA build matching your driver
pip install -r requirements.txt
cd third_party/handdagt/pointNet/pointnet2_ops_lib && pip install . && cd -   # PointNet++ CUDA operators
```

For RTX 50-series GPUs build the operators with `TORCH_CUDA_ARCH_LIST="12.0" pip install .` and a CUDA 12.8 build of
PyTorch. The ConvNeXt weights of HandDAGT are downloaded automatically on the first run.

## Data

Pass the dataset root with `--data_root`. The expected folder layout and the task split are defined in
`benchmark/dataset.py` and `benchmark/train.py`.

## Running

```bash
bash scripts/run_all.sh 0         # base model, Seq FT, JT, and all baselines with seed 0
```

or individual methods:

```bash
python benchmark/train.py --method finetune --out runs/seqft     # also trains checkpoints/base.pth once
python benchmark/train.py --method joint --base_epochs 20 --out runs/joint
python benchmark/run_cl.py --model nc_hpe --out runs/nc          # a baseline, see the table below
python benchmark/summarize.py runs/*                             # E_ovr, E_finger, E_palm, E_oft
```

Each stage prints the error of every seen task (`log.txt` when using the script). `--save_ckpt all` keeps the weights
after every task (default: after the last one), and `--save_preds` stores per-stage test predictions, which
`benchmark/viz.py` renders for qualitative figures.

All methods share the same backbone (HandDAGT), base model, optimizer (AdamW, lr 1e-4), 15 epochs per task, batch size
16, and a memory of 100 samples. Method-specific hyperparameters of the baselines are in `configs/baselines/`.

| Baseline | `--model` | Baseline | `--model` |
|---|---|---|---|
| SI | `si_hpe` | NC-FSCIL | `nc_hpe` |
| EWC | `ewc_hpe` | SLCA | `slca_hpe` |
| LwF | `lwf_hpe` | MAGR | `magr_hpe` |
| DER++ | `derpp_hpe` | ASAL | `asal_hpe` |
| TOPIC | `topic_hpe` | STAR | `er_star_hpe` |
| ProNC | `pro_nc_hpe` | | |

E_ovr, E_finger, and E_palm are averaged over all tasks after the last task, and E_oft is the average forgetting of the
earlier tasks.

## Layout

```
benchmark/train.py      data split, evaluation, base model, Seq FT, JT, ER
benchmark/run_cl.py     runner for the continual learning baselines on the shared protocol
benchmark/dataset.py    depth loading, cropping, augmentation
baselines/              continual learning baselines (adapted from mammoth)
third_party/handdagt/   HandDAGT backbone and PointNet++ operators (MIT)
```

## Acknowledgements

The backbone comes from [HandDAGT](https://github.com/cwc1260/HandDAGT) and the continual learning utilities from
[mammoth](https://github.com/aimagelab/mammoth).
