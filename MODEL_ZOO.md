# Model Zoo

This release repository contains the trained HERD-HCPR model and the corresponding RT-DETRv2-L baseline for `THPD`.

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\best.pth` | 174259224 | `1d247352b0f8cf7801f38f0fc0ae4aa2388ed0ce809bc009d743bcd940d4a7d8` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\confusion_matrix_note.txt` | 125 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\HERD_HCPR_THPD_E150_SUMMARY.md` | 4893 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\key_classes_epoch_metrics.csv` | 173492 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\performance_summary.csv` | 3114 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\performance_summary.json` | 3624 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\per_class_metrics.csv` | 588 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\per_class_metrics_latest.csv` | 588 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\train_config.yml` | 6735 | `` |
| `HERD_HCPR_THPD_master\weights\herd_hcpr_thpd_e150\train_results.jsonl` | 480861 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\BASELINE_VS_HERD_HCPR_TABLE.md` | 2110 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\best.pth` | 686038945 | `b4f69c8415e73828e1542a300c28b0431195f84420ebcf3d5e047a332256430d` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\confusion_matrix_note.txt` | 140 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\key_classes_epoch_metrics.csv` | 2961 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\performance_summary.csv` | 3413 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\performance_summary.json` | 3964 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\per_class_metrics.csv` | 589 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\per_class_metrics_latest.csv` | 589 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\train_config.yml` | 4476 | `` |
| `HERD_HCPR_THPD_master\weights\rtdetrv2_l_baseline_thpd\train_results.jsonl` | 3205 | `` |

Use the HERD-HCPR checkpoint with the HERD config:

`rtdetrv2_pytorch/configs/herd/herd_rtdetrv2_l_thpd_high_conf_stable_confguard_e150.yml`

Use the baseline checkpoint with the RT-DETRv2-L baseline config:

`rtdetrv2_pytorch/configs/herd/thpd_rtdetrv2_l_baseline_eval.yml`
