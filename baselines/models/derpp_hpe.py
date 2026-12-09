# -*- coding: utf-8 -*-
"""HandDAGT HPE: DER++ 风格的回放策略。"""

import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel

TRAIN_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length', 'teacher_img', 'teacher_pcl', 'teacher_center',
    'teacher_M', 'teacher_cube'
]


class DerppHPE(ContinualModel):
    NAME = 'derpp_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(DerppHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 DerppHPE。')

        self.buffer_capacity = getattr(args, 'buffer_size', 100)
        self.replay_memory = []
        self.buffer_stats = defaultdict(int)
        self.num_seen_examples = 0

        self.alpha = getattr(args, 'alpha', 1.0)
        self.beta = getattr(args, 'beta', 1.0)

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        loss = self._compute_hand_loss(batch_dict, helper)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        if self.replay_memory and task:
            replay_batch = self._sample_replay_batch(self.args.minibatch_size)
            replay_helper = replay_batch['helper']
            preds = self._forward_joints(replay_batch, replay_helper)
            loss = self.alpha * F.smooth_l1_loss(
                preds, replay_batch['logits']
            )
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            replay_batch = self._sample_replay_batch(self.args.minibatch_size)
            replay_helper = replay_batch['helper']
            preds = self._forward_joints(replay_batch, replay_helper)
            loss = self.beta * F.smooth_l1_loss(
                preds.transpose(1, 2), replay_batch['gt_xyz']
            )
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

        if epoch == 0:
            self._cache_current_batch(batch_dict, helper)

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

    def _forward_joints(self, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        return self.hand_model(pc, pc, img, helper, center, M, cube, cam_para)

    def _cache_current_batch(self, batch_dict, helper):
        batch_size = batch_dict['img'].size(0)
        with torch.no_grad():
            logits = self._forward_joints(batch_dict, helper).detach().cpu()
        for idx in range(batch_size):
            sample = {'category': batch_dict['category'][idx], 'helper': helper}
            for key in TRAIN_KEYS:
                value = batch_dict.get(key)
                sample[key] = None if value is None else value[idx].detach().cpu()
            sample['logits'] = logits[idx]
            self._reservoir_insert(sample)

    def _reservoir_insert(self, sample):
        if len(self.replay_memory) < self.buffer_capacity:
            self.replay_memory.append(sample)
            self.buffer_stats[sample['category']] += 1
        else:
            index = random.randint(0, self.num_seen_examples)
            if index < self.buffer_capacity:
                removed = self.replay_memory[index]
                self.buffer_stats[removed['category']] -= 1
                self.replay_memory[index] = sample
                self.buffer_stats[sample['category']] += 1
        self.num_seen_examples += 1

    def _sample_replay_batch(self, size):
        size = min(size, len(self.replay_memory))
        chosen = random.sample(range(len(self.replay_memory)), size)
        helper = self.replay_memory[chosen[0]]['helper']
        stacked = {'category': [], 'helper': helper}
        for key in TRAIN_KEYS:
            stacked[key] = []

        logits = []
        for idx in chosen:
            sample = self.replay_memory[idx]
            stacked['category'].append(sample['category'])
            logits.append(sample['logits'])
            for key in TRAIN_KEYS:
                value = sample[key]
                if value is not None:
                    stacked[key].append(value)

        for key in TRAIN_KEYS:
            if stacked[key]:
                stacked[key] = torch.stack(stacked[key], dim=0).to(self.device)
            else:
                stacked[key] = None
        stacked['logits'] = torch.stack(logits, dim=0).to(self.device)
        return stacked
