# FAPKD for Vehicle Trajectory Prediction

This repository contains PyTorch implementations of Future-Aware Privileged Knowledge Distillation (FAPKD) using STDAN and WSiP. During distillation, the teacher uses ground-truth future trajectories of neighboring vehicles. The student learns from the teacher's features, maneuver logits, and wavelet-transformed trajectory predictions, and predicts trajectories from observed histories at inference time.

## Repository layout

| Path | Contents |
| --- | --- |
| [FAPKD_STDAN](FAPKD_STDAN/) | Teacher and student implementations for STDAN |
| [FAPKD_WSiP](FAPKD_WSiP/) | Teacher and student implementations for WSiP |
| [NGSIM_preprocess_for_FAPKD.m](NGSIM_preprocess_for_FAPKD.m) | MATLAB script for preparing NGSIM |
| `Datasets/` | Local directory for processed data |

Each implementation has a `tea/` directory for the teacher and a `stu/` directory for the student. Each directory has its own `config.py`, `train.py`, and `test.py`.

## Installation

Create a Python environment and install the dependencies. For GPU training, use a PyTorch build compatible with your CUDA environment. MATLAB is needed only if you preprocess the raw NGSIM files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy scipy h5py tqdm scikit-learn timm pytorch-wavelets
```

Install `matplotlib` to run the optional STDAN visualization.

```bash
python -m pip install matplotlib
```

## Data preparation

Set `args['dataset']` in both `tea/config.py` and `stu/config.py` for the implementation you use. The default is `ngsim`.

| `args['dataset']` | Processed directory | Expected format |
| --- | --- | --- |
| `ngsim` | `Datasets/ngsim_processed/` | MATLAB files readable by `scipy.io.loadmat` |
| `highd` | `Datasets/highd_processed/` | MATLAB v7.3 files with HDF5 cell references for `tracks` |

Both loaders expect `TrainSet.mat` and `TestSet.mat` containing `traj` and `tracks` in the corresponding dataset format.

### NGSIM

Use the original per-recording trajectory text files for US-101 and I-80. Place them under `raw_data/` at the repository root with the following filenames. [U.S. DOT NGSIM dataset](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj/data)

```text
raw_data/
├── trajectories-0750am-0805am.txt
├── trajectories-0805am-0820am.txt
├── trajectories-0820am-0835am.txt
├── trajectories-0400-0415.txt
├── trajectories-0500-0515.txt
└── trajectories-0515-0530.txt
```

Run the script from the repository root with MATLAB on your `PATH`.

```bash
matlab -batch "NGSIM_preprocess_for_FAPKD"
```

The script builds maneuver labels and neighbor grids, then writes `TrainSet.mat`, `ValSet.mat`, and `TestSet.mat` to `Datasets/ngsim_processed/` using a 70/10/20 split within each recording.

### highD

Prepare `TrainSet.mat` and `TestSet.mat` in the format expected by `highddata_collect` and place them under `Datasets/highd_processed/`. The MATLAB script above is for NGSIM. See the [highD loader](FAPKD_STDAN/tea/loader.py) for the expected fields and indexing. [Official highD dataset](https://levelxdata.com/highd-dataset/)

## Training

Run the commands from the repository root. Train the teacher first, then train the student using that teacher's checkpoint for the same dataset.

```bash
# STDAN
python FAPKD_STDAN/tea/train.py
python FAPKD_STDAN/stu/train.py

# WSiP
python FAPKD_WSiP/tea/train.py
python FAPKD_WSiP/stu/train.py
```

Each implementation creates its own `checkpoints/` directory when it first saves a model. Checkpoints are named `<dataset>_best_model_teacher.pth` and `<dataset>_best_model_student.pth`.

The training scripts load `TrainSet.mat` for optimization and use masked MSE on `TestSet.mat` to select the best checkpoint. The NGSIM preprocessing script also emits `ValSet.mat`, which you can use for checkpoint selection by updating the training scripts if you need an independent test split.

## Evaluation

Evaluate the saved STDAN teacher or either saved student.

```bash
python FAPKD_STDAN/tea/test.py
python FAPKD_STDAN/stu/test.py
python FAPKD_WSiP/stu/test.py
```

The evaluation scripts print masked trajectory MSE, lateral and longitudinal maneuver confusion matrices, and RMSE by prediction step. They multiply the RMSE by `0.3048`, so check the coordinate units when preparing your own highD files.

The WSiP teacher evaluation script currently omits `nbr_fut_batch` from its model call. To run `python FAPKD_WSiP/tea/test.py`, pass `nbr_fut_batch` between `nbr_hist_batch` and `node_mask_batch` in the call to `net` in [the WSiP teacher test script](FAPKD_WSiP/tea/test.py).

### Visualization

With `args['dataset'] = 'ngsim'` in `FAPKD_STDAN/stu/config.py` and a saved STDAN student checkpoint, run the visualization script to write `output.png` to the current directory.

```bash
python FAPKD_STDAN/stu/visualization.py
```

## Citation

If you use FAPKD in your research, please cite the following paper.

```bibtex
@article{xue2026seeing,
  title={Seeing Beyond the Present: A Future-Aware Privileged Knowledge Distillation Framework for Vehicle Trajectory Prediction},
  author={Xue, Yuxi and Wang, Chao and Chen, Xiaobo and Qian, Jianjun and Yang, Jian},
  journal={IEEE Transactions on Multimedia},
  year={2026},
  publisher={IEEE}
}
```
