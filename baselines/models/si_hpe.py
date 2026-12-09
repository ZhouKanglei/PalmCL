# -*- coding: utf-8 -*-
"""HandDAGT HPE: SI（Synaptic Intelligence）策略。"""

import torch
import torch.nn as nn

from models.utils.continual_model import ContinualModel


class SiHPE(ContinualModel):
    NAME = 'si_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(SiHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 SiHPE。')

        self.checkpoint = self.net.get_params().data.clone().to(self.device)
        self.big_omega = None
        self.small_omega = 0
        self.xi = 1
        self.c = 1

    def penalty(self):
        self.module = self.net.module if hasattr(self.net, 'module') else self.net
        if self.big_omega is None:
            return torch.tensor(0.0, device=self.device)
        penalty = (self.big_omega *
                   ((self.module.get_params() - self.checkpoint) ** 2)).sum()
        return penalty

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        self.module = self.net.module if hasattr(self.net, 'module') else self.net
        self.opt.zero_grad()
        outputs = self._forward_joints(batch_dict, helper)
        penalty = self.penalty()
        loss = self._compute_hand_loss(batch_dict, helper) + self.c * penalty
        loss.backward()
        nn.utils.clip_grad.clip_grad_value_(self.module.parameters(), 1)
        self.opt.step()

        self.small_omega += self.args.lr * self.module.get_grads().data ** 2

        return loss.item()

    def end_task(self, dataset):
        self.module = self.net.module if hasattr(self.net, 'module') else self.net
        if self.big_omega is None:
            self.big_omega = torch.zeros_like(self.module.get_params()).to(self.device)

        self.big_omega += self.small_omega / (
            (self.module.get_params().data - self.checkpoint) ** 2 + self.xi
        )
        self.checkpoint = self.module.get_params().data.clone().to(self.device)
        self.small_omega = 0

    def _compute_hand_loss(self, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']
        gt_xyz = batch_dict['gt_xyz'].transpose(1, 2).contiguous()
        teacher_img = batch_dict['teacher_img']
        teacher_pcl = batch_dict['teacher_pcl']
        teacher_center = batch_dict['teacher_center']
        teacher_M = batch_dict['teacher_M']
        teacher_cube = batch_dict['teacher_cube']

        pc = points.transpose(1, 2).contiguous()
        teacher_pc = teacher_pcl.transpose(1, 2).contiguous()

        loss = self.hand_model.get_loss(
            pc, pc, img, helper, center, M, cube, cam_para,
            gt_xyz, teacher_pc, teacher_img, teacher_center, teacher_M, teacher_cube
        )
        return loss

    def _forward_joints(self, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        return self.hand_model(pc, pc, img, helper, center, M, cube, cam_para)
