"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import random 
import numpy as np 
from typing import List 
import re 

from ...core import register


__all__ = ['RTDETR', ]


@register()
class RTDETR(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, /
        backbone: nn.Module, 
        encoder: nn.Module, 
        decoder: nn.Module, 
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        
    def forward(self, x, targets=None):
        x = self.backbone(x)
        x = self.encoder(x)        
        x = self.decoder(x, targets)

        return x

    def apply_herd_training_policy(self, herd_cfg):
        """Apply a config-driven HERD fine-tuning policy.

        The same mechanism supports two HERD modes:

        * baseline-preserving calibration, where only ``dec_role_head`` is
          trainable;
        * HERD-Core controlled fine-tuning, where selected decoder layers,
          score heads, and role heads are trainable while backbone/encoder and
          localization heads can stay frozen.
        """
        herd_cfg = dict(herd_cfg or {})
        if not herd_cfg.get('freeze_detector', False):
            return None

        patterns = herd_cfg.get('trainable_param_patterns', ['^decoder//.dec_role_head'])
        patterns = [re.compile(str(p)) for p in patterns]
        trainable, frozen = 0, 0
        trainable_names = []
        for name, param in self.named_parameters():
            keep_trainable = any(pattern.search(name) for pattern in patterns)
            param.requires_grad = bool(keep_trainable)
            if keep_trainable:
                trainable += int(param.numel())
                trainable_names.append(name)
            else:
                frozen += int(param.numel())

        self.herd_freeze_detector = True
        self.herd_trainable_param_names = trainable_names
        self.herd_keep_frozen_modules_eval = bool(herd_cfg.get('keep_frozen_modules_eval', True))
        self.herd_train_decoder_mode = bool(herd_cfg.get('train_decoder_mode', False))
        self.herd_freeze_backbone_eval = bool(herd_cfg.get('freeze_backbone_eval', True))
        self.herd_freeze_encoder_eval = bool(herd_cfg.get('freeze_encoder_eval', True))
        module_patterns = herd_cfg.get('trainable_module_patterns', [])
        self.herd_trainable_module_patterns = [re.compile(str(p)) for p in module_patterns]
        return {'trainable': trainable, 'frozen': frozen, 'patterns': [p.pattern for p in patterns]}

    def apply_herd_frozen_train_mode(self):
        """Keep frozen modules stable while allowing configured HERD parts to train."""
        if not getattr(self, 'herd_freeze_detector', False):
            return

        if getattr(self, 'herd_freeze_backbone_eval', True):
            self.backbone.eval()
        if getattr(self, 'herd_freeze_encoder_eval', True):
            self.encoder.eval()

        # For HERD-Core, the decoder can run in training mode while only the
        # selected parameters receive gradients. This enables decoder denoising
        # and auxiliary supervision without updating the frozen detector trunk.
        if getattr(self, 'herd_train_decoder_mode', False):
            self.decoder.train()
            return

        # Conservative calibration: keep the detector in eval mode, then reopen
        # only explicitly trainable leaves/modules such as role heads.
        self.decoder.eval()
        patterns = getattr(self, 'herd_trainable_module_patterns', [])
        for name, module in self.named_modules():
            if not name:
                continue
            has_trainable_param = any(p.requires_grad for p in module.parameters(recurse=False))
            pattern_match = any(p.search(name) for p in patterns)
            if has_trainable_param or pattern_match:
                module.train()
    
    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self 
