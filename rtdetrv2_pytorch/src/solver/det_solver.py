"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import time 
import json
import datetime
from pathlib import Path

import torch 

from ..misc import dist_utils, profiler_utils
from ..zoo.rtdetr.herd_reporting import (
    HERD_EVAL_NAMES,
    TARGET_FIELDS,
    append_csv,
    append_jsonl,
    baseline_target_summary,
    coco_per_class_metrics,
    copy_if_exists,
    ensure_dir,
    herd_eval_dict,
    load_baseline_metrics,
    performance_summary,
    target_compare_message,
    target_summary,
    write_csv,
    write_summary_files,
)

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


class DetSolver(BaseSolver):
    
    def fit(self, ):
        print("Start training")
        self.train()
        args = self.cfg

        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f'number of trainable parameters: {n_parameters}')

        yaml_cfg = getattr(args, 'yaml_cfg', {})
        herd_cfg = yaml_cfg.get('herd', {})
        herd_enabled = bool(herd_cfg.get('enabled', False))
        performance_dir = ensure_dir(yaml_cfg.get('herd_performance_dir', None)) if herd_enabled else None
        baseline = load_baseline_metrics(yaml_cfg.get('herd_baseline_dir', None)) if herd_enabled else {}
        target_names = self._get_herd_target_names(herd_cfg)
        baseline_targets = baseline_target_summary(baseline, target_names) if herd_enabled else {}
        best_metric_name = yaml_cfg.get('herd_best_metric', 'target_AP50-95')
        best_metric_value = float('-inf')
        best_stat = {'epoch': -1, best_metric_name: best_metric_value}
        best_report = None
        last_report = None
        early_stop_enabled = bool(yaml_cfg.get('early_stop_enabled', yaml_cfg.get('herd_early_stop_enabled', False)))
        early_stop_metric = yaml_cfg.get('early_stop_metric', best_metric_name)
        early_stop_patience = int(yaml_cfg.get('early_stop_patience', 12))
        early_stop_min_epoch = int(yaml_cfg.get('early_stop_min_epoch', 0))
        early_stop_min_delta = float(yaml_cfg.get('early_stop_min_delta', 0.0))
        early_stop_best = float('-inf')
        early_stop_wait = 0
        quality_gate_enabled = bool(yaml_cfg.get('herd_quality_gate_enabled', False))
        quality_gate_epoch = int(yaml_cfg.get('herd_quality_gate_epoch', 35))
        quality_gate_min_target_ap5095_delta = float(
            yaml_cfg.get('herd_quality_gate_min_target_ap50_95_delta', -0.02)
        )
        quality_gate_max_confuser_as_target = float(
            yaml_cfg.get('herd_quality_gate_max_confuser_as_target_rate', 0.30)
        )
        quality_gate_min_target_ap_mean_delta = yaml_cfg.get(
            'herd_quality_gate_min_target_ap_mean_delta',
            None,
        )
        quality_gate_min_target_recall_mean_delta = yaml_cfg.get(
            'herd_quality_gate_min_target_recall_mean_delta',
            None,
        )

        if performance_dir and dist_utils.is_main_process():
            self._prepare_performance_dir(performance_dir, yaml_cfg)

        start_time = time.time()
        start_epcoch = self.last_epoch + 1
        
        for epoch in range(start_epcoch, args.epoches):

            self.train_dataloader.set_epoch(epoch)
            # self.train_dataloader.dataset.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            
            train_stats = train_one_epoch(
                self.model, 
                self.criterion, 
                self.train_dataloader, 
                self.optimizer, 
                self.device, 
                epoch, 
                max_norm=args.clip_max_norm, 
                print_freq=args.print_freq, 
                ema=self.ema, 
                scaler=self.scaler, 
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer
            )

            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            
            self.last_epoch += 1

            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, 
                self.criterion, 
                self.postprocessor, 
                self.val_dataloader, 
                self.evaluator, 
                self.device
            )

            # TODO 
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f'Test/{k}_{i}'.format(k), v, epoch)

            epoch_report = self._build_epoch_report(
                epoch,
                train_stats,
                test_stats,
                coco_evaluator,
                herd_enabled,
                target_names,
                baseline_targets,
            )
            last_report = epoch_report
            primary_metric = float(epoch_report.get(best_metric_name, test_stats.get('coco_eval_bbox', [float('-inf')])[0]))
            is_best = primary_metric > best_metric_value
            if is_best:
                best_metric_value = primary_metric
                best_stat = {'epoch': epoch, best_metric_name: primary_metric}
                best_report = epoch_report
                if self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best.pth')
                    if coco_evaluator is not None and dist_utils.is_main_process() and "bbox" in coco_evaluator.coco_eval:
                        torch.save(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval_best.pth")

            if dist_utils.is_main_process():
                if herd_enabled and target_names:
                    print(target_compare_message(epoch, epoch_report, baseline_targets, herd_eval_dict(test_stats)))
                if performance_dir:
                    self._write_epoch_performance(
                        performance_dir,
                        epoch_report,
                        coco_evaluator,
                        is_best,
                    )

            print(f'best_stat: {best_stat}')

            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                **{f'herd_{k}': v for k, v in epoch_report.items() if isinstance(v, (int, float))},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "/n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

            if quality_gate_enabled and herd_enabled:
                gate = self._check_herd_quality_gate(
                    epoch_report,
                    epoch + 1,
                    quality_gate_epoch,
                    quality_gate_min_target_ap5095_delta,
                    quality_gate_max_confuser_as_target,
                    quality_gate_min_target_ap_mean_delta,
                    quality_gate_min_target_recall_mean_delta,
                )
                if gate is not None and dist_utils.is_main_process():
                    self._write_quality_gate_status(performance_dir, gate)
                    if not gate['passed']:
                        print("HERD quality gate failed: " + gate['message'])
                if gate is not None and not gate['passed']:
                    break

            if early_stop_enabled:
                early_value = float(epoch_report.get(early_stop_metric, primary_metric))
                if early_value > early_stop_best + early_stop_min_delta:
                    early_stop_best = early_value
                    early_stop_wait = 0
                else:
                    early_stop_wait += 1
                if (epoch + 1) >= early_stop_min_epoch and early_stop_wait >= early_stop_patience:
                    print(
                        "HERD early stopping: "
                        f"metric={early_stop_metric} best={early_stop_best:.6f} "
                        f"wait={early_stop_wait} patience={early_stop_patience} epoch={epoch}"
                    )
                    break

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

        if performance_dir and dist_utils.is_main_process():
            self._finalize_performance_dir(
                performance_dir,
                yaml_cfg,
                best_report or last_report or {},
                best_stat.get('epoch', -1),
                n_parameters,
                last_report,
            )


    def val(self, ):
        self.eval()
        
        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, self.evaluator, self.device)
                
        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")
        
        return test_stats, coco_evaluator

    @staticmethod
    def _get_herd_target_names(herd_cfg):
        for key in ('target_class_names', 'target_names'):
            value = herd_cfg.get(key, None)
            if value:
                return [str(x) for x in value]
        class_names = herd_cfg.get('class_names', [])
        ids = herd_cfg.get('target_class_ids', herd_cfg.get('target_ids', []))
        return [str(class_names[int(i)]) for i in ids if 0 <= int(i) < len(class_names)]

    @staticmethod
    def _prepare_performance_dir(performance_dir, yaml_cfg):
        try:
            import yaml
            text = yaml.safe_dump(yaml_cfg, sort_keys=False, allow_unicode=True)
        except Exception:
            text = json.dumps(yaml_cfg, indent=2, ensure_ascii=False)
        (performance_dir / 'train_config.yml').write_text(text, encoding='utf-8')
        (performance_dir / 'confusion_matrix_note.txt').write_text(
            'HERD reports target-confuser rates during validation; full confusion matrix is not produced by the official COCO evaluator./n',
            encoding='utf-8',
        )

    @staticmethod
    def _build_epoch_report(epoch, train_stats, test_stats, coco_evaluator, herd_enabled, target_names, baseline_targets):
        per_class = coco_per_class_metrics(coco_evaluator)
        target_metrics = target_summary(per_class, target_names) if herd_enabled else {}
        herd_metrics = herd_eval_dict(test_stats) if herd_enabled else {}
        coco = test_stats.get('coco_eval_bbox', [])
        report = {
            'epoch': int(epoch),
            'train_loss': float(train_stats.get('loss', 0.0)),
            'mAP50-95': float(coco[0]) if len(coco) > 0 else 0.0,
            'mAP50': float(coco[1]) if len(coco) > 1 else 0.0,
            'Recall_AR100': float(coco[8]) if len(coco) > 8 else 0.0,
        }
        report.update(target_metrics)
        for key in TARGET_FIELDS:
            report[f'{key}_baseline'] = float(baseline_targets.get(key, 0.0))
            report[f'{key}_delta'] = float(report.get(key, 0.0) - baseline_targets.get(key, 0.0))
        report.update(herd_metrics)
        report.update(DetSolver._derived_priority_metrics(report))
        return report

    @staticmethod
    def _derived_priority_metrics(report):
        ap50 = float(report.get('target_AP50', 0.0))
        ap5095 = float(report.get('target_AP50-95', 0.0))
        ap50_base = float(report.get('target_AP50_baseline', 0.0))
        ap5095_base = float(report.get('target_AP50-95_baseline', 0.0))
        recall50 = float(report.get('target_Recall50_AR100', 0.0))
        recall5095 = float(report.get('target_Recall50-95_AR100', 0.0))
        recall50_base = float(report.get('target_Recall50_AR100_baseline', 0.0))
        recall5095_base = float(report.get('target_Recall50-95_AR100_baseline', 0.0))

        target_ap_mean = 0.5 * (ap50 + ap5095)
        target_ap_mean_baseline = 0.5 * (ap50_base + ap5095_base)
        target_recall_mean = 0.5 * (recall50 + recall5095)
        target_recall_mean_baseline = 0.5 * (recall50_base + recall5095_base)
        ap50_delta = ap50 - ap50_base
        ap5095_delta = ap5095 - ap5095_base
        recall50_delta = recall50 - recall50_base
        recall5095_delta = recall5095 - recall5095_base
        high_conf70 = float(report.get('target_high_conf_recall_iou50_score70', 0.0))
        high_conf80 = float(report.get('target_high_conf_recall_iou50_score80', 0.0))
        high_conf90 = float(report.get('target_high_conf_recall_iou50_score90', 0.0))
        high_conf50 = float(report.get('target_high_conf_recall_iou50_score50', 0.0))
        high_conf60 = float(report.get('target_high_conf_recall_iou50_score60', 0.0))
        confuser = float(report.get('confuser_as_target_rate', 0.0))
        confuser70 = float(report.get('confuser_as_target_rate_score70', 0.0))
        confuser80 = float(report.get('confuser_as_target_rate_score80', 0.0))
        confuser90 = float(report.get('confuser_as_target_rate_score90', 0.0))
        guard_penalty = (
            max(0.0, -ap50_delta)
            + max(0.0, -ap5095_delta)
            + max(0.0, -recall50_delta)
            + max(0.0, -recall5095_delta)
        )
        guarded_high_conf_score = (
            high_conf70
            + 0.5 * high_conf80
            + 0.25 * high_conf90
            + 2.0 * (ap50_delta + ap5095_delta + recall50_delta + recall5095_delta)
            - 8.0 * guard_penalty
            - 0.05 * confuser
        )
        high_conf_band_weighted = (
            0.10 * high_conf50
            + 0.15 * high_conf60
            + 0.30 * high_conf70
            + 0.30 * high_conf80
            + 0.15 * high_conf90
        )
        guarded_high_conf_band_score = (
            high_conf_band_weighted
            + 1.25 * (ap5095_delta + recall5095_delta)
            + 0.50 * (ap50_delta + recall50_delta)
            - 10.0 * guard_penalty
            - 0.03 * confuser
            - 0.35 * confuser70
            - 0.25 * confuser80
            - 0.15 * confuser90
        )
        strict_ap_penalty = (
            10.0 * max(0.0, -ap5095_delta)
            + 4.0 * max(0.0, -ap50_delta)
            + 16.0 * max(0.0, -recall5095_delta)
            + 24.0 * max(0.0, -recall50_delta)
        )
        guarded_high_conf_strict_score = guarded_high_conf_band_score - strict_ap_penalty
        return {
            'priority_recall_iou30': float(report.get('target_recall_iou30', 0.0)),
            'priority_recall_iou50': float(report.get('target_recall_iou50', 0.0)),
            'priority_macro_recall': target_recall_mean,
            'guarded_high_conf_score': guarded_high_conf_score,
            'target_high_conf_recall_iou50_score70_80_mean': 0.5 * (high_conf70 + high_conf80),
            'target_high_conf_recall_iou50_score50_90_weighted': high_conf_band_weighted,
            'target_high_conf_recall_iou50_score70_90_mean': (high_conf70 + high_conf80 + high_conf90) / 3.0,
            'guarded_high_conf_band_score': guarded_high_conf_band_score,
            'guarded_high_conf_strict_score': guarded_high_conf_strict_score,
            'target_AP_mean': target_ap_mean,
            'target_AP_mean_baseline': target_ap_mean_baseline,
            'target_AP_mean_delta': target_ap_mean - target_ap_mean_baseline,
            'target_Recall_mean': target_recall_mean,
            'target_Recall_mean_baseline': target_recall_mean_baseline,
            'target_Recall_mean_delta': target_recall_mean - target_recall_mean_baseline,
        }

    @staticmethod
    def _check_herd_quality_gate(
        epoch_report,
        completed_epochs,
        gate_epoch,
        min_target_ap5095_delta,
        max_confuser_as_target,
        min_target_ap_mean_delta=None,
        min_target_recall_mean_delta=None,
    ):
        if completed_epochs < gate_epoch:
            return None

        failures = []
        ap5095_delta = float(epoch_report.get('target_AP50-95_delta', 0.0))
        confuser_rate = float(epoch_report.get('confuser_as_target_rate', 0.0))
        ap_mean_delta = float(epoch_report.get('target_AP_mean_delta', 0.0))
        recall_mean_delta = float(epoch_report.get('target_Recall_mean_delta', 0.0))

        if ap5095_delta < min_target_ap5095_delta:
            failures.append(
                f"target_AP50-95_delta={ap5095_delta:.6f} < {min_target_ap5095_delta:.6f}"
            )
        if confuser_rate > max_confuser_as_target:
            failures.append(
                f"confuser_as_target_rate={confuser_rate:.6f} > {max_confuser_as_target:.6f}"
            )
        if min_target_ap_mean_delta is not None and ap_mean_delta < float(min_target_ap_mean_delta):
            failures.append(
                f"target_AP_mean_delta={ap_mean_delta:.6f} < {float(min_target_ap_mean_delta):.6f}"
            )
        if min_target_recall_mean_delta is not None and recall_mean_delta < float(min_target_recall_mean_delta):
            failures.append(
                f"target_Recall_mean_delta={recall_mean_delta:.6f} < {float(min_target_recall_mean_delta):.6f}"
            )

        passed = len(failures) == 0
        return {
            'passed': passed,
            'completed_epochs': int(completed_epochs),
            'gate_epoch': int(gate_epoch),
            'target_AP50-95_delta': ap5095_delta,
            'target_AP_mean_delta': ap_mean_delta,
            'target_Recall_mean_delta': recall_mean_delta,
            'confuser_as_target_rate': confuser_rate,
            'priority_recall_iou30': float(epoch_report.get('priority_recall_iou30', 0.0)),
            'priority_recall_iou50': float(epoch_report.get('priority_recall_iou50', 0.0)),
            'priority_macro_recall': float(epoch_report.get('priority_macro_recall', 0.0)),
            'failures': failures,
            'message': '; '.join(failures) if failures else 'passed',
            'next_action': (
                'stop current run and switch to HERD-DPM / HERD-MAL / HERD-PAR optimization'
                if failures else 'continue training'
            ),
        }

    @staticmethod
    def _write_quality_gate_status(performance_dir, gate):
        if performance_dir is None:
            return
        status_path = performance_dir / 'quality_gate_status.json'
        status_path.write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding='utf-8')
        if not gate['passed']:
            (performance_dir / 'HERD_QUALITY_GATE_FAILED.txt').write_text(
                gate['message'] + '/n' + gate['next_action'] + '/n',
                encoding='utf-8',
            )

    @staticmethod
    def _write_epoch_performance(performance_dir, epoch_report, coco_evaluator, is_best):
        fields = [
            'epoch',
            'train_loss',
            'mAP50-95',
            'mAP50',
            'Recall_AR100',
            *TARGET_FIELDS,
            *[f'{key}_baseline' for key in TARGET_FIELDS],
            *[f'{key}_delta' for key in TARGET_FIELDS],
            'priority_recall_iou30',
            'priority_recall_iou50',
            'priority_macro_recall',
            'guarded_high_conf_score',
            'guarded_high_conf_band_score',
            'target_high_conf_recall_iou50_score70_80_mean',
            'target_high_conf_recall_iou50_score70_90_mean',
            'target_high_conf_recall_iou50_score50_90_weighted',
            'target_AP_mean',
            'target_AP_mean_baseline',
            'target_AP_mean_delta',
            'target_Recall_mean',
            'target_Recall_mean_baseline',
            'target_Recall_mean_delta',
            *HERD_EVAL_NAMES,
        ]
        append_csv(performance_dir / 'key_classes_epoch_metrics.csv', epoch_report, fields)
        append_jsonl(performance_dir / 'train_results.jsonl', epoch_report)

        per_class = coco_per_class_metrics(coco_evaluator)
        if per_class:
            write_csv(performance_dir / 'per_class_metrics_latest.csv', per_class, ['class_id', 'class_name', 'AP50', 'AP50-95', 'Recall50_AR100', 'Recall50-95_AR100'])
            if is_best:
                write_csv(performance_dir / 'per_class_metrics.csv', per_class, ['class_id', 'class_name', 'AP50', 'AP50-95', 'Recall50_AR100', 'Recall50-95_AR100'])
                if coco_evaluator is not None and "bbox" in coco_evaluator.coco_eval:
                    torch.save(coco_evaluator.coco_eval["bbox"].eval, performance_dir / 'eval_best.pth')

    def _finalize_performance_dir(self, performance_dir, yaml_cfg, best_report, best_epoch, n_parameters, last_report):
        if not best_report:
            return
        summary = performance_summary(
            model_name='herd_rtdetrv2_l',
            test_stats={'coco_eval_bbox': [
                best_report.get('mAP50-95', 0.0),
                best_report.get('mAP50', 0.0),
                None,
                None,
                None,
                None,
                None,
                None,
                best_report.get('Recall_AR100', 0.0),
            ]},
            target_metrics={key: best_report.get(key, 0.0) for key in TARGET_FIELDS},
            best_epoch=best_epoch,
            n_parameters=n_parameters,
            train_loss=float((last_report or best_report).get('train_loss', 0.0)),
            config=yaml_cfg,
        )
        for key, value in best_report.items():
            if key in summary:
                continue
            try:
                summary[key] = float(value)
            except (TypeError, ValueError):
                summary[key] = value
        write_summary_files(performance_dir, summary)
        copy_if_exists(self.output_dir / 'best.pth', performance_dir / 'best.pth')
        copy_if_exists(self.output_dir / 'last.pth', performance_dir / 'last.pth')
        copy_if_exists(self.output_dir / 'eval_best.pth', performance_dir / 'eval_best.pth')
