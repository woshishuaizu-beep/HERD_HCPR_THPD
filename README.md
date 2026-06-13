# HERD-HCPR for THPD building-condition detection

This is a clean release repository for the HERD-HCPR object-detection experiments used in the manuscript. It contains code and model configuration files. Trained checkpoints are distributed as GitHub Release assets rather than ordinary Git blobs. It does not include any dataset images or annotations.

## Contents

- `rtdetrv2_pytorch/`: RT-DETRv2/HERD-HCPR implementation and training/evaluation tools.
- `weights/`: expected local checkpoint directory after downloading the release assets.
- `MODEL_ZOO.md`: checkpoint list, file sizes and SHA256 checksums.
- `rtdetrv2_pytorch/configs/release/dataset_paths_template.yml`: editable template for local dataset paths.

## Dataset

Use the corresponding anonymized dataset release. Place or link the dataset so that the COCO layout is available locally, then update the dataset paths in the YAML configs if needed.

Expected COCO-style folders:

```text
COCO_Standard/
  annotations/
  train2017/
  val2017/
  test2017/
```

## Evaluation

From the repository root:

```powershell
cd rtdetrv2_pytorch
python tools/train.py -c configs/herd/herd_rtdetrv2_l_thpd_high_conf_stable_confguard_e150.yml -r ../weights/herd_hcpr_thpd_e150/best.pth --test-only -d cuda
```

Baseline RT-DETRv2-L:

```powershell
cd rtdetrv2_pytorch
python tools/train.py -c configs/herd/thpd_rtdetrv2_l_baseline_eval.yml -r ../weights/rtdetrv2_l_baseline_thpd/best.pth --test-only -d cuda
```

If the dataset is not located at the original experiment path, edit the `train_dataloader` and `val_dataloader` image/annotation paths in the config files before running.

## Important notes

- HERD-HCPR checkpoints include HERD-specific modules such as role-aware heads and logit adapters; load them with HERD configs, not plain RT-DETR configs.
- The repository intentionally excludes ablation runs, intermediate checkpoints, local caches, datasets and temporary outputs.
- Large `.pth` checkpoint files are distributed through GitHub Releases or a DOI-bearing archive rather than ordinary Git blobs.
