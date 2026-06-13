"""One-batch HERD smoke test.

This validates that a HERD config can load weights, build optimizer groups,
run one training forward/backward step, and run one validation postprocess pass.
It is intentionally not a performance evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig, yaml_utils  # noqa: E402
from src.misc import dist_utils  # noqa: E402
from src.solver import TASKS  # noqa: E402


def _to_device_targets(targets, device):
    return [{k: v.to(device) for k, v in t.items()} for t in targets]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-u", "--update", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-backward", action="store_true")
    args = parser.parse_args()

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    update = yaml_utils.parse_cli(args.update)
    update["seed"] = args.seed
    cfg = YAMLConfig(args.config, **update)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.train()

    model = solver.model
    criterion = solver.criterion
    optimizer = solver.optimizer
    device = solver.device

    model.train()
    criterion.train()
    batch = next(iter(solver.train_dataloader))
    samples, targets = batch
    samples = samples.to(device)
    targets = _to_device_targets(targets, device)

    outputs = model(samples, targets=targets)
    loss_dict = criterion(outputs, targets, epoch=0, step=0, global_step=0)
    loss = sum(loss_dict.values())
    if not args.skip_backward:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
        optimizer.step()

    model.eval()
    criterion.eval()
    with torch.no_grad():
        val_samples, val_targets = next(iter(solver.val_dataloader))
        val_samples = val_samples.to(device)
        val_targets = _to_device_targets(val_targets, device)
        val_outputs = model(val_samples)
        orig_target_sizes = torch.stack([t["orig_size"] for t in val_targets], dim=0)
        results = solver.postprocessor(val_outputs, orig_target_sizes)

    module = dist_utils.de_parallel(model)
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    summary = {
        "ok": True,
        "device": str(device),
        "total_parameters": total,
        "trainable_parameters": trainable,
        "loss": float(loss.detach().cpu()),
        "loss_keys": sorted(loss_dict.keys()),
        "pred_logits_shape": list(outputs["pred_logits"].shape),
        "pred_boxes_shape": list(outputs["pred_boxes"].shape),
        "has_pred_roles": "pred_roles" in outputs,
        "has_pred_features": "pred_features" in outputs,
        "val_batch_size": len(results),
        "val_first_num_boxes": int(results[0]["boxes"].shape[0]) if results else 0,
    }
    print(json.dumps(summary, indent=2))
    dist_utils.cleanup()


if __name__ == "__main__":
    main()
