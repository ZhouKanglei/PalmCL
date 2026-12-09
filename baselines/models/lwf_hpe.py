# -*- coding: utf-8 -*-
"""HandDAGT HPE: LwF（Learning without Forgetting）策略。"""

import copy

import torch
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel


class LwfHPE(ContinualModel):
    NAME = 'lwf_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(LwfHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 LwfHPE。')

        self.old_net = None
        self.current_task = 0
        self.alpha = getattr(args, 'alpha', 0.5)

    def begin_task(self, dataset):
        # 保存上一任务的模型快照
        if self.current_task > 0:
            self.old_net = copy.deepcopy(self.hand_model).to(self.device).eval()
        self.current_task += 1

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        loss = self._compute_hand_loss(batch_dict, helper)
        preds = self._forward_joints(batch_dict, helper)

        if self.old_net is not None:
            with torch.no_grad():
                old_preds = self._forward_joints(batch_dict, helper, model=self.old_net)
            loss = loss + self.alpha * F.mse_loss(preds, old_preds)

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        return loss.item()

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

    def _forward_joints(self, batch_dict, helper, model=None):
        if model is None:
            model = self.hand_model
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        return model(pc, pc, img, helper, center, M, cube, cam_para)
