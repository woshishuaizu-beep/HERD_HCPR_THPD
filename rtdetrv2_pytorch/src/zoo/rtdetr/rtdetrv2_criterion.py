"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch 
import torch.nn as nn 
import torch.distributed
import torch.nn.functional as F 
import torchvision

import copy

from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from .herd_utils import HERDConfig, ROLE_HARD_CONFUSER, ROLE_TARGET, expand_cxcywh
from ...misc.dist_utils import get_world_size, is_dist_available_and_initialized
from ...core import register


@register()
class RTDETRCriterionv2(nn.Module):
    """ This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    __share__ = ['num_classes', 'herd']
    __inject__ = ['matcher', ]

    def __init__(self, /
        matcher, 
        weight_dict, 
        losses, 
        alpha=0.2, 
        gamma=2.0, 
        num_classes=80, 
        boxes_weight_format=None,
        share_matched_indices=False,
        herd=None):
        """Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            num_classes: number of object categories, omitting the special no-object category
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            boxes_weight_format: format for boxes weight (iou, )
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses 
        self.boxes_weight_format = boxes_weight_format
        self.share_matched_indices = share_matched_indices
        self.alpha = alpha
        self.gamma = gamma
        self.herd = HERDConfig(herd, num_classes=num_classes)

    def loss_labels_focal(self, outputs, targets, indices, num_boxes):
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes+1)[..., :-1]
        loss = torchvision.ops.sigmoid_focal_loss(src_logits, target, self.alpha, self.gamma, reduction='none')
        if self.herd.enabled and src_logits.shape[-1] == self.herd.num_classes:
            loss = loss * self.herd.class_loss_weights(src_logits.device, src_logits.dtype).view(1, 1, -1)
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes

        return {'loss_focal': loss}

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, values=None):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        if values is None:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
            ious = torch.diag(ious).detach()
        else:
            ious = values

        src_logits = outputs['pred_logits']
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        matched_scores = ious.to(target_score_o.dtype)
        if self.herd.enabled and target_classes_o.numel() > 0:
            target_mask = self.herd.is_target(target_classes_o)
            if target_mask.any() and self.herd.target_score_floor > 0:
                floor = torch.full_like(matched_scores[target_mask], self.herd.target_score_floor)
                matched_scores[target_mask] = torch.maximum(matched_scores[target_mask], floor)
        target_score_o[idx] = matched_scores
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score
        
        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
        if self.herd.enabled and src_logits.shape[-1] == self.herd.num_classes:
            loss = loss * self.herd.class_loss_weights(src_logits.device, src_logits.dtype).view(1, 1, -1)
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes

        losses = {'loss_vfl': loss}
        if self.herd.enabled and target_classes_o.numel() > 0 and src_logits.shape[-1] == self.herd.num_classes:
            target_mask = self.herd.is_target(target_classes_o)
            if target_mask.any():
                matched_logits = src_logits[idx][target_mask, target_classes_o[target_mask]]
                recall_loss = F.binary_cross_entropy_with_logits(
                    matched_logits,
                    torch.ones_like(matched_logits),
                    reduction='none',
                )
                if self.herd.target_recall_focal_gamma > 0:
                    prob = matched_logits.sigmoid().detach()
                    recall_loss = recall_loss * (1 - prob).pow(self.herd.target_recall_focal_gamma)
                target_labels = target_classes_o[target_mask]
                if self.herd.target_class_balanced_losses:
                    losses['loss_target_recall'] = self._target_class_balanced_mean(recall_loss, target_labels)
                else:
                    losses['loss_target_recall'] = recall_loss.sum() / max(float(target_mask.sum().item()), 1.0)
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])

        losses = {}
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        if self.herd.enabled and target_classes_o.numel() > 0:
            target_mask = self.herd.is_target(target_classes_o)
            bbox_weight = torch.ones_like(target_classes_o, dtype=loss_bbox.dtype, device=loss_bbox.device)
            bbox_weight[target_mask] = self.herd.target_bbox_loss_weight
            loss_bbox = loss_bbox.sum(-1) * bbox_weight
            losses['loss_bbox'] = loss_bbox.sum() / num_boxes
        else:
            losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        giou_target_boxes = target_boxes
        target_mask = None
        if self.herd.enabled and target_classes_o.numel() > 0:
            target_mask = self.herd.is_target(target_classes_o)
            if target_mask.any() and self.herd.target_envelope_expand_ratio > 0:
                giou_target_boxes = target_boxes.clone()
                giou_target_boxes[target_mask] = expand_cxcywh(
                    giou_target_boxes[target_mask],
                    self.herd.target_envelope_expand_ratio,
                )
        loss_giou = 1 - torch.diag(generalized_box_iou(/
            box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(giou_target_boxes)))
        loss_giou = loss_giou if boxes_weight is None else loss_giou * boxes_weight
        if self.herd.enabled and target_mask is not None:
            giou_weight = torch.ones_like(loss_giou)
            giou_weight[target_mask] = self.herd.target_giou_loss_weight
            loss_giou = loss_giou * giou_weight
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        if self.herd.enabled and target_mask is not None and target_mask.any():
            center_loss = F.l1_loss(src_boxes[target_mask, :2], target_boxes[target_mask, :2], reduction='none')
            center_loss = center_loss.sum(-1)
            if self.herd.target_class_balanced_losses:
                losses['loss_target_center'] = self._target_class_balanced_mean(
                    center_loss,
                    target_classes_o[target_mask],
                )
            else:
                losses['loss_target_center'] = center_loss.sum() / max(float(target_mask.sum().item()), 1.0)
        return losses

    def loss_roles(self, outputs, targets, indices, num_boxes):
        if not self.herd.enabled or 'pred_roles' not in outputs:
            return {}
        src_roles = outputs['pred_roles']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])

        target_roles = torch.full(
            src_roles.shape[:2],
            self.herd.background_role_id,
            dtype=torch.int64,
            device=src_roles.device,
        )
        if target_classes_o.numel() > 0:
            target_roles[idx] = self.herd.labels_to_roles(target_classes_o)

        role_weight = self.herd.role_loss_weights(src_roles.device, src_roles.dtype)
        loss_role = F.cross_entropy(src_roles.transpose(1, 2), target_roles, weight=role_weight)
        return {'loss_role': loss_role}

    def loss_role_contrast(self, outputs, targets, indices, num_boxes):
        if not self.herd.enabled or 'pred_features' not in outputs:
            return {}
        idx = self._get_src_permutation_idx(indices)
        features = outputs['pred_features'][idx]
        if features.numel() == 0:
            return {'loss_role_contrast': outputs['pred_logits'].sum() * 0.0}

        labels = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        roles = self.herd.labels_to_roles(labels)
        target_feat = F.normalize(features[roles == ROLE_TARGET], dim=-1)
        confuser_feat = F.normalize(features[roles == ROLE_HARD_CONFUSER], dim=-1)

        zero = outputs['pred_logits'].sum() * 0.0
        losses = []
        if target_feat.numel() > 0 and confuser_feat.numel() > 0:
            cross_sim = target_feat @ confuser_feat.transpose(0, 1)
            losses.append(F.relu(cross_sim - self.herd.contrast_margin).mean())

        if target_feat.shape[0] > 1 and self.herd.target_cohesion_weight > 0:
            sim = target_feat @ target_feat.transpose(0, 1)
            keep = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
            losses.append((1 - sim[keep]).clamp(min=0).mean() * self.herd.target_cohesion_weight)

        if not losses:
            return {'loss_role_contrast': zero}
        return {'loss_role_contrast': torch.stack(losses).sum()}

    def loss_priority_margin(self, outputs, targets, indices, num_boxes):
        """Separate configured target classes from hard confusers at logit level.

        This is intentionally role-aware rather than category-count aware: the
        same YAML target/hard-confuser lists define the margin groups on any
        dataset. For matched target GTs, hard-confuser logits are pushed below
        the true target logit. For matched hard-confuser GTs, target logits are
        pushed below the true confuser logit. The loss optimizes the exact HERD
        failure mode we care about: target/confuser swaps.
        """
        if not self.herd.enabled or 'pred_logits' not in outputs:
            return {}
        if not self.herd.target_class_ids or not self.herd.hard_confuser_class_ids:
            return {'loss_priority_margin': outputs['pred_logits'].sum() * 0.0}

        idx = self._get_src_permutation_idx(indices)
        logits = outputs['pred_logits'][idx]
        labels = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        if logits.numel() == 0 or labels.numel() == 0:
            return {'loss_priority_margin': outputs['pred_logits'].sum() * 0.0}

        target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=logits.device)
        confuser_ids = torch.tensor(self.herd.hard_confuser_class_ids, dtype=torch.long, device=logits.device)
        margin = float(self.herd.priority_margin)
        topk = max(int(self.herd.priority_margin_topk), 1)

        losses = []
        target_mask = self.herd.is_target(labels)
        if target_mask.any():
            true_logits = logits[target_mask, labels[target_mask]].unsqueeze(-1)
            rival_logits = logits[target_mask].index_select(dim=-1, index=confuser_ids)
            if rival_logits.shape[-1] > topk:
                rival_logits = rival_logits.topk(topk, dim=-1).values
            losses.append(F.relu(margin + rival_logits - true_logits).mean())

        confuser_mask = self.herd.is_hard_confuser(labels)
        if confuser_mask.any():
            true_logits = logits[confuser_mask, labels[confuser_mask]].unsqueeze(-1)
            rival_logits = logits[confuser_mask].index_select(dim=-1, index=target_ids)
            if rival_logits.shape[-1] > topk:
                rival_logits = rival_logits.topk(topk, dim=-1).values
            losses.append(F.relu(margin + rival_logits - true_logits).mean())

        if not losses:
            return {'loss_priority_margin': outputs['pred_logits'].sum() * 0.0}
        return {'loss_priority_margin': torch.stack(losses).mean()}

    def loss_scale_prior(self, outputs, targets, indices, num_boxes):
        if not self.herd.enabled or not self.herd.has_scale_priors:
            return {}
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        labels = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        if src_boxes.numel() == 0:
            return {'loss_scale_prior': outputs['pred_logits'].sum() * 0.0}

        target_mask = self.herd.is_target(labels)
        if not target_mask.any():
            return {'loss_scale_prior': outputs['pred_logits'].sum() * 0.0}

        src_boxes = src_boxes[target_mask]
        labels = labels[target_mask]
        bounds = self.herd.scale_prior_bounds(labels)
        if bounds is None:
            return {'loss_scale_prior': outputs['pred_logits'].sum() * 0.0}

        area = (src_boxes[:, 2] * src_boxes[:, 3]).clamp(min=1e-8)
        aspect = (src_boxes[:, 2] / src_boxes[:, 3].clamp(min=1e-8)).clamp(min=1e-8)
        log_area = area.log()
        log_aspect = aspect.log()

        penalties = []
        if bounds["valid_area"].any():
            low = bounds["area_low"].to(src_boxes.device).log()
            high = bounds["area_high"].to(src_boxes.device).log()
            area_penalty = F.relu(low - log_area).pow(2) + F.relu(log_area - high).pow(2)
            penalties.append(area_penalty[bounds["valid_area"]])
        if bounds["valid_aspect"].any():
            low = bounds["aspect_low"].to(src_boxes.device).log()
            high = bounds["aspect_high"].to(src_boxes.device).log()
            aspect_penalty = F.relu(low - log_aspect).pow(2) + F.relu(log_aspect - high).pow(2)
            penalties.append(aspect_penalty[bounds["valid_aspect"]])

        if not penalties:
            return {'loss_scale_prior': outputs['pred_logits'].sum() * 0.0}
        return {'loss_scale_prior': torch.cat(penalties).mean()}

    def loss_priority_dense_match(self, outputs, targets, indices, num_boxes):
        """HERD-DPM/PAR: one-to-many supervision for configured target classes.

        Hungarian matching gives each GT one primary query. For priority
        heritage classes, this loss adds a small training-only auxiliary route:
        the top-k target-like queries around each target GT also receive class,
        center and gentle box-quality supervision. Inference remains unchanged.
        """
        if not self.herd.enabled or 'pred_logits' not in outputs or 'pred_boxes' not in outputs:
            return {}
        if not self.herd.target_class_ids or self.herd.priority_dense_topk <= 0:
            return {'loss_priority_dense_match': outputs['pred_logits'].sum() * 0.0}

        pairs = self._select_priority_pairs(
            outputs,
            targets,
            role='target',
            topk=self.herd.priority_dense_topk,
            min_iou=self.herd.priority_dense_min_iou,
        )
        if not pairs:
            return {'loss_priority_dense_match': outputs['pred_logits'].sum() * 0.0}

        target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=outputs['pred_logits'].device)
        confuser_ids = torch.tensor(self.herd.hard_confuser_class_ids, dtype=torch.long, device=outputs['pred_logits'].device)
        losses = []
        loss_labels = []
        for item in pairs:
            pred_logits = outputs['pred_logits'][item['batch_idx'], item['query_idx']]
            pred_boxes = outputs['pred_boxes'][item['batch_idx'], item['query_idx']]
            tgt = targets[int(item['batch_idx'].item())]
            labels = tgt['labels'][item['target_idx']]
            tgt_boxes = tgt['boxes'][item['target_idx']]

            pair_iou = torch.diag(
                box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes))[0]
            ).detach()
            score_target = pair_iou.clamp(min=self.herd.priority_dense_score_floor, max=1.0)
            true_logits = pred_logits.gather(1, labels.unsqueeze(1)).squeeze(1)
            cls_loss = F.binary_cross_entropy_with_logits(true_logits, score_target, reduction='none')

            if confuser_ids.numel() > 0:
                rival_logits = pred_logits.index_select(dim=-1, index=confuser_ids)
                rival_logits = rival_logits.max(dim=-1).values
                cls_loss = cls_loss + F.relu(self.herd.priority_margin + rival_logits - true_logits)

            other_target_ids = target_ids
            if other_target_ids.numel() > 1:
                target_logits = pred_logits.index_select(dim=-1, index=other_target_ids)
                same = other_target_ids.unsqueeze(0) == labels.unsqueeze(1)
                rival_target = target_logits.masked_fill(same, -1e4).max(dim=-1).values
                cls_loss = cls_loss + 0.5 * F.relu(self.herd.priority_margin + rival_target - true_logits)

            bbox_loss = F.l1_loss(pred_boxes, tgt_boxes, reduction='none').sum(-1)
            center_loss = F.l1_loss(pred_boxes[:, :2], tgt_boxes[:, :2], reduction='none').sum(-1)
            giou_loss = 1 - torch.diag(
                generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes))
            )
            quality_weight = (1.0 + (1.0 - pair_iou)).detach()
            dense_loss = (
                cls_loss
                + self.herd.priority_dense_bbox_weight * bbox_loss
                + self.herd.priority_dense_giou_weight * giou_loss
                + self.herd.priority_dense_center_weight * center_loss
            ) * quality_weight

            if 'pred_roles' in outputs:
                role_logits = outputs['pred_roles'][item['batch_idx'], item['query_idx']]
                role_target = torch.full_like(labels, ROLE_TARGET)
                dense_loss = dense_loss + 0.25 * F.cross_entropy(role_logits, role_target, reduction='none')

            losses.append(dense_loss)
            loss_labels.append(labels)

        losses = torch.cat(losses)
        loss_labels = torch.cat(loss_labels)
        if self.herd.target_class_balanced_losses:
            return {'loss_priority_dense_match': self._target_class_balanced_mean(losses, loss_labels)}
        return {'loss_priority_dense_match': losses.mean()}

    def loss_target_quality_score(self, outputs, targets, indices, num_boxes):
        """HERD-TQS: per-target-class quality scoring for AP50/AP50-95.

        Dense recall can raise low-quality target boxes too much. This loss
        makes target-class logits approximate localization quality on selected
        target candidates, so high-IoU boxes rank ahead of loose envelopes. It
        is class-balanced across configured target categories.
        """
        if not self.herd.enabled or 'pred_logits' not in outputs or 'pred_boxes' not in outputs:
            return {}
        if not self.herd.target_class_ids or self.herd.target_quality_topk <= 0:
            return {'loss_target_quality_score': outputs['pred_logits'].sum() * 0.0}

        pairs = self._select_priority_pairs(
            outputs,
            targets,
            role='target',
            topk=self.herd.target_quality_topk,
            min_iou=self.herd.target_quality_min_iou,
            center_cost=self.herd.target_quality_center_cost,
        )
        if not pairs:
            return {'loss_target_quality_score': outputs['pred_logits'].sum() * 0.0}

        target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=outputs['pred_logits'].device)
        confuser_ids = torch.tensor(self.herd.hard_confuser_class_ids, dtype=torch.long, device=outputs['pred_logits'].device)
        losses = []
        loss_labels = []
        for item in pairs:
            pred_logits = outputs['pred_logits'][item['batch_idx'], item['query_idx']]
            pred_boxes = outputs['pred_boxes'][item['batch_idx'], item['query_idx']]
            tgt = targets[int(item['batch_idx'].item())]
            labels = tgt['labels'][item['target_idx']]
            tgt_boxes = tgt['boxes'][item['target_idx']]

            pair_iou = torch.diag(
                box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes))[0]
            ).detach().clamp(min=0.0, max=1.0)
            quality = pair_iou.pow(self.herd.target_quality_score_power)
            if self.herd.target_quality_score_floor > 0:
                quality = quality.clamp(min=self.herd.target_quality_score_floor)

            true_logits = pred_logits.gather(1, labels.unsqueeze(1)).squeeze(1)
            quality_loss = F.binary_cross_entropy_with_logits(true_logits, quality, reduction='none')

            rival_losses = []
            if confuser_ids.numel() > 0:
                rival_confuser = pred_logits.index_select(dim=-1, index=confuser_ids).max(dim=-1).values
                rival_losses.append(F.relu(self.herd.target_quality_rank_margin + rival_confuser - true_logits))
            if target_ids.numel() > 1:
                target_logits = pred_logits.index_select(dim=-1, index=target_ids)
                same = target_ids.unsqueeze(0) == labels.unsqueeze(1)
                rival_target = target_logits.masked_fill(same, -1e4).max(dim=-1).values
                rival_losses.append(0.5 * F.relu(self.herd.target_quality_rank_margin + rival_target - true_logits))
            if rival_losses:
                quality_loss = quality_loss + torch.stack(rival_losses, dim=0).mean(dim=0)

            losses.append(quality_loss)
            loss_labels.append(labels)

        losses = torch.cat(losses)
        loss_labels = torch.cat(loss_labels)
        if self.herd.target_class_balanced_losses:
            return {'loss_target_quality_score': self._target_class_balanced_mean(losses, loss_labels)}
        return {'loss_target_quality_score': losses.mean()}

    def loss_high_conf_priority(self, outputs, targets, indices, num_boxes):
        """HERD-HCPR: high-confidence priority recall shaping.

        RT-DETRv2-L already reaches very high target R@0.5 on TQVGDC, so the
        useful target is not merely more low-score detections. This loss lifts
        reliable matched target boxes into high-confidence score bands, while
        softly preventing hard-confuser matches from receiving high target
        probabilities. It is intentionally attached to configured target and
        hard-confuser roles only, so the same mechanism transfers by YAML.
        """
        if not self.herd.enabled or 'pred_logits' not in outputs or 'pred_boxes' not in outputs:
            return {}
        if not self.herd.target_class_ids:
            return {'loss_high_conf_priority': outputs['pred_logits'].sum() * 0.0}

        idx = self._get_src_permutation_idx(indices)
        logits = outputs['pred_logits'][idx]
        boxes = outputs['pred_boxes'][idx]
        labels = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        if logits.numel() == 0 or labels.numel() == 0:
            return {'loss_high_conf_priority': outputs['pred_logits'].sum() * 0.0}

        ious = torch.diag(
            box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target_boxes))[0]
        ).detach().clamp(min=0.0, max=1.0)
        center_l1 = (boxes[:, :2] - target_boxes[:, :2]).abs().sum(-1).detach()
        high_quality = (ious >= self.herd.high_conf_min_iou) & (
            center_l1 <= self.herd.high_conf_max_center_l1
        )

        pieces = []
        target_labels_for_balance = []
        target_mask = self.herd.is_target(labels) & high_quality
        if target_mask.any():
            target_logits = logits[target_mask, labels[target_mask]]
            prob = target_logits.sigmoid().detach()
            score_target = ious[target_mask].pow(self.herd.high_conf_score_power)
            score_floor = torch.full_like(score_target, self.herd.high_conf_target_score)
            score_target = torch.maximum(score_target, score_floor).clamp(max=0.98)
            promote = F.binary_cross_entropy_with_logits(
                target_logits,
                score_target,
                reduction='none',
            )
            if self.herd.high_conf_focal_gamma > 0:
                promote = promote * (1.0 - prob).clamp(min=0.0).pow(self.herd.high_conf_focal_gamma)

            target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=logits.device)
            if target_ids.numel() > 1 and self.herd.high_conf_other_target_margin > 0:
                target_group_logits = logits[target_mask].index_select(dim=-1, index=target_ids)
                same = target_ids.unsqueeze(0) == labels[target_mask].unsqueeze(1)
                rival_target = target_group_logits.masked_fill(same, -1e4).max(dim=-1).values
                promote = promote + F.relu(
                    self.herd.high_conf_other_target_margin + rival_target - target_logits
                )

            if self.herd.target_class_balanced_losses:
                pieces.append(self._target_class_balanced_mean(promote, labels[target_mask]))
            else:
                pieces.append(promote.mean())
            target_labels_for_balance.append(labels[target_mask])

            if 'pred_roles' in outputs and self.herd.high_conf_role_weight > 0:
                role_logits = outputs['pred_roles'][idx][target_mask]
                role_target = torch.full(
                    (role_logits.shape[0],),
                    ROLE_TARGET,
                    dtype=torch.long,
                    device=role_logits.device,
                )
                pieces.append(
                    self.herd.high_conf_role_weight
                    * F.cross_entropy(role_logits, role_target, reduction='mean')
                )

        if self.herd.hard_confuser_class_ids and self.herd.high_conf_confuser_weight > 0:
            confuser_mask = self.herd.is_hard_confuser(labels) & high_quality
            if confuser_mask.any():
                target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=logits.device)
                target_probs = logits[confuser_mask].index_select(dim=-1, index=target_ids).sigmoid()
                ceiling = float(self.herd.high_conf_confuser_ceiling)
                suppress = F.relu(target_probs - ceiling).pow(2).mean()
                pieces.append(self.herd.high_conf_confuser_weight * suppress)

                if 'pred_roles' in outputs and self.herd.high_conf_role_weight > 0:
                    role_probs = F.softmax(outputs['pred_roles'][idx][confuser_mask], dim=-1)
                    target_role_prob = role_probs[..., ROLE_TARGET]
                    role_suppress = F.relu(target_role_prob - ceiling).pow(2).mean()
                    pieces.append(
                        self.herd.high_conf_role_weight
                        * self.herd.high_conf_confuser_weight
                        * role_suppress
                    )

        if not pieces:
            return {'loss_high_conf_priority': outputs['pred_logits'].sum() * 0.0}
        return {'loss_high_conf_priority': torch.stack(pieces).sum()}

    def loss_baseline_anchor(self, outputs, targets, indices, num_boxes):
        """HERD-BATR: baseline-anchored trust region for stable calibration.

        High-confidence calibration can improve early, then drift as the small
        adapter overfits target score bands. The frozen RT-DETRv2-L score head
        is used as an in-graph teacher: HERD may make bounded role-aware
        adjustments, but large target/confuser logit shifts are penalized.
        Matched target detections are also prevented from falling below their
        baseline confidence, which helps keep R50/R50-95 from eroding.
        """
        if not self.herd.enabled or 'pred_logits' not in outputs or 'pred_base_logits' not in outputs:
            return {}
        logits = outputs['pred_logits']
        base_logits = outputs['pred_base_logits'].detach()
        if logits.numel() == 0 or base_logits.shape != logits.shape:
            return {'loss_baseline_anchor': outputs['pred_logits'].sum() * 0.0}

        device = logits.device
        dtype = logits.dtype
        weights = torch.full((self.num_classes,), float(self.herd.anchor_other_weight), dtype=dtype, device=device)
        if self.herd.target_class_ids:
            weights[torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=device)] = float(
                self.herd.anchor_target_weight
            )
        if self.herd.hard_confuser_class_ids:
            weights[torch.tensor(self.herd.hard_confuser_class_ids, dtype=torch.long, device=device)] = float(
                self.herd.anchor_confuser_weight
            )

        pieces = []
        if float(weights.sum().item()) > 0:
            delta = logits - base_logits
            radius = float(self.herd.anchor_logit_trust_radius)
            excess = F.relu(delta.abs() - radius).pow(2) * weights.view(1, 1, -1)
            denom = weights.sum().clamp(min=1.0) * max(float(delta.shape[0] * delta.shape[1]), 1.0)
            pieces.append(excess.sum() / denom)

        idx = self._get_src_permutation_idx(indices)
        matched_logits = logits[idx]
        matched_base = base_logits[idx]
        labels = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        if matched_logits.numel() > 0 and labels.numel() > 0:
            target_mask = self.herd.is_target(labels)
            if target_mask.any():
                cur = matched_logits[target_mask, labels[target_mask]].sigmoid()
                base = matched_base[target_mask, labels[target_mask]].sigmoid()
                floor = (base - float(self.herd.anchor_target_floor_slack)).clamp(min=0.0)
                floor_loss = F.relu(floor - cur).pow(2)
                if self.herd.target_class_balanced_losses:
                    pieces.append(self._target_class_balanced_mean(floor_loss, labels[target_mask]))
                else:
                    pieces.append(floor_loss.mean())

            if self.herd.hard_confuser_class_ids and self.herd.target_class_ids:
                confuser_mask = self.herd.is_hard_confuser(labels)
                if confuser_mask.any():
                    target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=device)
                    cur_target = matched_logits[confuser_mask].index_select(dim=-1, index=target_ids).sigmoid()
                    base_target = matched_base[confuser_mask].index_select(dim=-1, index=target_ids).sigmoid()
                    ceiling = (base_target + float(self.herd.anchor_confuser_target_slack)).clamp(max=1.0)
                    pieces.append(F.relu(cur_target - ceiling).pow(2).mean())

        if not pieces:
            return {'loss_baseline_anchor': outputs['pred_logits'].sum() * 0.0}
        return {'loss_baseline_anchor': torch.stack(pieces).sum()}

    def loss_matchability(self, outputs, targets, indices, num_boxes):
        """HERD-MAL: suppress target logits on hard-confuser-like matches."""
        if not self.herd.enabled or 'pred_logits' not in outputs or 'pred_boxes' not in outputs:
            return {}
        if not self.herd.target_class_ids or not self.herd.hard_confuser_class_ids:
            return {'loss_matchability': outputs['pred_logits'].sum() * 0.0}

        pairs = self._select_priority_pairs(
            outputs,
            targets,
            role='hard_confuser',
            topk=self.herd.matchability_topk,
            min_iou=self.herd.matchability_min_iou,
        )
        if not pairs:
            return {'loss_matchability': outputs['pred_logits'].sum() * 0.0}

        target_ids = torch.tensor(self.herd.target_class_ids, dtype=torch.long, device=outputs['pred_logits'].device)
        losses = []
        for item in pairs:
            pred_logits = outputs['pred_logits'][item['batch_idx'], item['query_idx']]
            pred_boxes = outputs['pred_boxes'][item['batch_idx'], item['query_idx']]
            tgt = targets[int(item['batch_idx'].item())]
            labels = tgt['labels'][item['target_idx']]
            tgt_boxes = tgt['boxes'][item['target_idx']]

            pair_iou = torch.diag(
                box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes))[0]
            ).detach()
            target_logits = pred_logits.index_select(dim=-1, index=target_ids)
            suppress = F.binary_cross_entropy_with_logits(
                target_logits,
                torch.zeros_like(target_logits),
                reduction='none',
            ).mean(-1)

            true_logits = pred_logits.gather(1, labels.unsqueeze(1)).squeeze(1)
            promote_target = pair_iou.clamp(min=0.25, max=1.0)
            promote = F.binary_cross_entropy_with_logits(true_logits, promote_target, reduction='none')
            loss = (
                self.herd.matchability_target_suppress_weight * suppress
                + self.herd.matchability_confuser_promote_weight * promote
            )
            losses.append(loss.mean())

        return {'loss_matchability': torch.stack(losses).mean()}

    def _select_priority_pairs(self, outputs, targets, role, topk, min_iou, center_cost=None):
        pred_logits = outputs['pred_logits']
        pred_boxes = outputs['pred_boxes']
        device = pred_logits.device
        if center_cost is None:
            center_cost = self.herd.priority_dense_center_cost
        pairs = []
        for batch_idx, tgt in enumerate(targets):
            labels = tgt['labels']
            boxes = tgt['boxes']
            if labels.numel() == 0:
                continue
            if role == 'target':
                keep = self.herd.is_target(labels)
            elif role == 'hard_confuser':
                keep = self.herd.is_hard_confuser(labels)
            else:
                keep = torch.ones_like(labels, dtype=torch.bool)
            if not keep.any():
                continue

            kept_indices = torch.nonzero(keep, as_tuple=False).flatten()
            kept_labels = labels[kept_indices]
            kept_boxes = boxes[kept_indices]
            logits_b = pred_logits[batch_idx]
            boxes_b = pred_boxes[batch_idx]
            probs = logits_b.sigmoid()
            class_score = probs[:, kept_labels]
            ious = box_iou(box_cxcywh_to_xyxy(boxes_b), box_cxcywh_to_xyxy(kept_boxes))[0]
            center_dist = torch.cdist(boxes_b[:, :2], kept_boxes[:, :2], p=1)
            score = class_score + self.herd.priority_dense_iou_gain * ious - float(center_cost) * center_dist
            k = min(int(topk), score.shape[0])
            if k <= 0:
                continue

            query_list = []
            target_list = []
            for tgt_col in range(score.shape[1]):
                selected = torch.topk(score[:, tgt_col], k=k, dim=0).indices
                valid = ious[selected, tgt_col] >= float(min_iou)
                if valid.any():
                    selected = selected[valid]
                else:
                    selected = selected[:1]
                query_list.append(selected)
                target_list.append(kept_indices[tgt_col].expand_as(selected).clone())

            if query_list:
                pairs.append(
                    {
                        'batch_idx': torch.tensor(batch_idx, dtype=torch.long, device=device),
                        'query_idx': torch.cat(query_list).to(device),
                        'target_idx': torch.cat(target_list).to(device),
                    }
                )
        return pairs

    def _target_class_balanced_mean(self, values, labels):
        if values.numel() == 0:
            return values.sum() * 0.0
        means = []
        for cls_id in self.herd.target_class_ids:
            mask = labels == int(cls_id)
            if mask.any():
                means.append(values[mask].mean())
        if not means:
            return values.mean()
        return torch.stack(means).mean()

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'boxes': self.loss_boxes,
            'focal': self.loss_labels_focal,
            'vfl': self.loss_labels_vfl,
            'roles': self.loss_roles,
            'role_contrast': self.loss_role_contrast,
            'priority_margin': self.loss_priority_margin,
            'scale_prior': self.loss_scale_prior,
            'priority_dense_match': self.loss_priority_dense_match,
            'matchability': self.loss_matchability,
            'target_quality_score': self.loss_target_quality_score,
            'high_conf_priority': self.loss_high_conf_priority,
            'baseline_anchor': self.loss_baseline_anchor,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    @staticmethod
    def _is_herd_specific_loss(loss):
        return loss in (
            'roles',
            'role_contrast',
            'priority_margin',
            'scale_prior',
            'priority_dense_match',
            'matchability',
            'target_quality_score',
            'high_conf_priority',
            'baseline_anchor',
        )

    def forward(self, outputs, targets, **kwargs):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
        
        # Retrieve the matching between the outputs of the last layer and the targets
        matched = self.matcher(outputs_without_aux, targets)
        indices = matched['indices']

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            meta = self.get_loss_meta_info(loss, outputs, targets, indices)            
            l_dict = self.get_loss(loss, outputs, targets, indices, num_boxes, **meta)
            l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
            l_dict = self._scale_herd_runtime_losses(loss, l_dict, kwargs)
            losses.update(l_dict)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                if not self.share_matched_indices:
                    matched = self.matcher(aux_outputs, targets)
                    indices = matched['indices']
                for loss in self.losses:
                    if loss in ('priority_dense_match', 'matchability', 'target_quality_score', 'high_conf_priority', 'baseline_anchor') and not self._apply_priority_loss_to_aux(loss):
                        continue
                    meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices)
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = self._scale_herd_runtime_losses(loss, l_dict, kwargs)
                    l_dict = {k + f'_aux_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # In case of cdn auxiliary losses. For rtdetr
        if 'dn_aux_outputs' in outputs:
            assert 'dn_meta' in outputs, ''
            indices = self.get_cdn_matched_indices(outputs['dn_meta'], targets)
            dn_num_boxes = num_boxes * outputs['dn_meta']['dn_num_group']
            for i, aux_outputs in enumerate(outputs['dn_aux_outputs']):
                for loss in self.losses:
                    if loss in ('priority_dense_match', 'matchability', 'target_quality_score', 'high_conf_priority', 'baseline_anchor'):
                        continue
                    meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices)
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, dn_num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = self._scale_herd_runtime_losses(loss, l_dict, kwargs)
                    l_dict = {k + f'_dn_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # In case of encoder auxiliary losses. For rtdetr v2
        if 'enc_aux_outputs' in outputs:
            assert 'enc_meta' in outputs, ''
            class_agnostic = outputs['enc_meta']['class_agnostic']
            if class_agnostic:
                orig_num_classes = self.num_classes
                self.num_classes = 1
                enc_targets = copy.deepcopy(targets)
                for t in enc_targets:
                    t['labels'] = torch.zeros_like(t["labels"])
            else:
                enc_targets = targets

            for i, aux_outputs in enumerate(outputs['enc_aux_outputs']):
                matched = self.matcher(aux_outputs, targets)
                indices = matched['indices']
                for loss in self.losses:
                    if self._is_herd_specific_loss(loss):
                        continue
                    meta = self.get_loss_meta_info(loss, aux_outputs, enc_targets, indices)
                    l_dict = self.get_loss(loss, aux_outputs, enc_targets, indices, num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = self._scale_herd_runtime_losses(loss, l_dict, kwargs)
                    l_dict = {k + f'_enc_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)
            
            if class_agnostic:
                self.num_classes = orig_num_classes

        return losses

    def _apply_priority_loss_to_aux(self, loss):
        if loss == 'priority_dense_match':
            return bool(self.herd.raw.get('priority_dense_apply_aux', True))
        if loss == 'matchability':
            return bool(self.herd.raw.get('matchability_apply_aux', True))
        if loss == 'target_quality_score':
            return bool(self.herd.raw.get('target_quality_apply_aux', True))
        if loss == 'high_conf_priority':
            return bool(self.herd.raw.get('high_conf_apply_aux', False))
        if loss == 'baseline_anchor':
            return bool(self.herd.raw.get('anchor_apply_aux', False))
        return True

    def _scale_herd_runtime_losses(self, loss, loss_dict, runtime_kwargs):
        if not loss_dict or not self.herd.enabled:
            return loss_dict
        if loss == 'priority_dense_match':
            scale = self._runtime_scale(
                runtime_kwargs,
                start_key='priority_dense_start_epoch',
                warmup_key='priority_dense_warmup_epochs',
                scale_key='priority_dense_runtime_scale',
            )
        elif loss == 'matchability':
            scale = self._runtime_scale(
                runtime_kwargs,
                start_key='matchability_start_epoch',
                warmup_key='matchability_warmup_epochs',
                scale_key='matchability_runtime_scale',
            )
        elif loss == 'target_quality_score':
            scale = self._runtime_scale(
                runtime_kwargs,
                start_key='target_quality_start_epoch',
                warmup_key='target_quality_warmup_epochs',
                scale_key='target_quality_runtime_scale',
            )
        elif loss == 'high_conf_priority':
            scale = self._runtime_scale(
                runtime_kwargs,
                start_key='high_conf_start_epoch',
                warmup_key='high_conf_warmup_epochs',
                scale_key='high_conf_runtime_scale',
            )
        elif loss == 'baseline_anchor':
            scale = self._runtime_scale(
                runtime_kwargs,
                start_key='anchor_start_epoch',
                warmup_key='anchor_warmup_epochs',
                scale_key='anchor_runtime_scale',
            )
        else:
            return loss_dict
        return {k: v * scale for k, v in loss_dict.items()}

    def _runtime_scale(self, runtime_kwargs, start_key, warmup_key, scale_key):
        epoch = int(runtime_kwargs.get('epoch', 0) or 0)
        start_epoch = int(self.herd.raw.get(start_key, 0))
        warmup_epochs = int(self.herd.raw.get(warmup_key, 0))
        max_scale = float(self.herd.raw.get(scale_key, 1.0))
        if epoch < start_epoch:
            return 0.0
        if warmup_epochs <= 0:
            return max_scale
        progress = float(epoch - start_epoch + 1) / float(max(warmup_epochs, 1))
        return max_scale * max(0.0, min(1.0, progress))

    def get_loss_meta_info(self, loss, outputs, targets, indices):
        if self.boxes_weight_format is None:
            return {}

        src_boxes = outputs['pred_boxes'][self._get_src_permutation_idx(indices)]
        target_boxes = torch.cat([t['boxes'][j] for t, (_, j) in zip(targets, indices)], dim=0)

        if self.boxes_weight_format == 'iou':
            iou, _ = box_iou(box_cxcywh_to_xyxy(src_boxes.detach()), box_cxcywh_to_xyxy(target_boxes))
            iou = torch.diag(iou)
        elif self.boxes_weight_format == 'giou':
            iou = torch.diag(generalized_box_iou(/
                box_cxcywh_to_xyxy(src_boxes.detach()), box_cxcywh_to_xyxy(target_boxes)))
        else:
            raise AttributeError()

        if loss in ('boxes', ):
            meta = {'boxes_weight': iou}
        elif loss in ('vfl', ):
            meta = {'values': iou}
        else:
            meta = {}

        return meta

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        """get_cdn_matched_indices
        """
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]
        num_gts = [len(t['labels']) for t in targets]
        device = targets[0]['labels'].device
        
        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append((torch.zeros(0, dtype=torch.int64, device=device), /
                    torch.zeros(0, dtype=torch.int64,  device=device)))
        
        return dn_match_indices
