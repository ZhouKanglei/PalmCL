# -*- coding: utf-8 -*-
"""HandDAGT HPE: Online EWC 策略。"""

import torch

from models.utils.continual_model import ContinualModel

TRAIN_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length', 'teacher_img', 'teacher_pcl', 'teacher_center',
    'teacher_M', 'teacher_cube'
]
TEST_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length'
]


class EwcHPE(ContinualModel):
    NAME = 'ewc_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(EwcHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 EwcHPE。')

        self.checkpoint = None
        self.fish = None

        self.args.gamma = getattr(self.args, 'gamma', 1.0)
        self.args.e_lambda = getattr(self.args, 'e_lambda', 1.0)

    def penalty(self):
        if self.checkpoint is None:
            return torch.tensor(0.0, device=self.device)
        penalty = (self.fish * ((self.module.get_params() - self.checkpoint) ** 2)).sum()
        return penalty

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        self.opt.zero_grad()
        loss = self._compute_hand_loss(batch_dict, helper) + self.args.e_lambda * self.penalty()
        loss.backward()
        self.opt.step()

        return loss.item()

    def end_task(self, dataset):
        self.module = self.net.module if hasattr(self.net, 'module') else self.net
        fish = torch.zeros_like(self.module.get_params())

        for batch in dataset.train_loader:
            batch_dict = self._prepare_batch_dict(batch, dataset=dataset, phase='train')
            helper = batch_dict.get('helper')
            if helper is None:
                continue
            self.opt.zero_grad()
            loss = -1 * self._compute_hand_loss(batch_dict, helper)
            exp_cond_prob = torch.mean(torch.exp(loss.detach().clone()))
            loss = torch.mean(loss)
            loss.backward()
            fish += exp_cond_prob * self.module.get_grads() ** 2

        denom = max(1, len(dataset.train_loader) * self.args.batch_size)
        fish /= denom

        if self.fish is None:
            self.fish = fish
        else:
            self.fish *= self.args.gamma
            self.fish += fish

        self.checkpoint = self.module.get_params().data.clone()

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

    def _prepare_batch_dict(self, batch, dataset=None, phase='train'):
        *data_items, categories = batch
        key_pool = TRAIN_KEYS if len(data_items) >= len(TRAIN_KEYS) else TEST_KEYS

        batch_dict = {}
        for key, tensor in zip(key_pool, data_items):
            if torch.is_tensor(tensor):
                batch_dict[key] = tensor.to(self.device)
            else:
                batch_dict[key] = tensor

        for key in TRAIN_KEYS:
            batch_dict.setdefault(key, None)

        batch_dict['category'] = list(categories)
        if dataset is not None and batch_dict['category']:
            helper = dataset.get_category_helper(batch_dict['category'][0], phase=phase)
        else:
            helper = None
        batch_dict['helper'] = helper
        return batch_dict
