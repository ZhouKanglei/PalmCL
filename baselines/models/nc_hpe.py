# -*- coding: utf-8 -*-
"""HandDAGT HPE: NC 风格的正交约束持续学习策略。"""

import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel
from utils.metrics import DRLoss

TRAIN_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length', 'teacher_img', 'teacher_pcl', 'teacher_center',
    'teacher_M', 'teacher_cube'
]


def generate_random_orthogonal_matrix(feat_dim, num_classes):
    rand_mat = np.random.random(size=(feat_dim, num_classes))
    orth_vec, _ = np.linalg.qr(rand_mat)
    orth_vec = torch.tensor(orth_vec).float()
    return orth_vec


class NcHPE(ContinualModel):
    NAME = 'nc_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(NcHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 NcHPE。')

        self.lambda1 = getattr(args, 'alpha', 1.0)
        self.buffer_capacity = getattr(args, 'buffer_size', 100)
        self.replay_memory = []
        self.buffer_stats = defaultdict(int)
        self.num_seen_examples = 0

        self.orth_vec = None
        self.num_tasks = args.n_tasks + 1 if getattr(args, 'fewshot', False) else args.n_tasks
        self.dr_loss = DRLoss()

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        loss_d_score = self._compute_hand_loss(batch_dict, helper)
        cur_feats = self._extract_features(batch_dict, helper)
        cur_labels = self._category_to_index(batch_dict['category'])

        if self.replay_memory:
            replay_batch = self._sample_replay_batch(self.args.minibatch_size)
            replay_helper = replay_batch['helper']
            loss_m_score = self._compute_hand_loss(replay_batch, replay_helper)
            buf_feats = self._extract_features(replay_batch, replay_helper)
            buf_labels = self._category_to_index(replay_batch['category'])

            joint_feats = torch.cat([buf_feats, cur_feats], dim=0)
            joint_labels = torch.cat([buf_labels, cur_labels], dim=0)
            loss_reg = self._orth_reg_loss(joint_feats, joint_labels)
            loss = loss_d_score + loss_m_score + self.lambda1 * loss_reg
        else:
            loss = loss_d_score

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self._cache_current_batch(batch_dict)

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

    def _extract_features(self, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        latents, _joints, _pc1, _feat1, _img_xyz, _pc_img_feat = self.hand_model.encode(
            pc, pc, img, helper, center, M, cube, cam_para
        )
        feats = latents.reshape(latents.size(0), -1)
        return feats

    def _orth_reg_loss(self, feats, labels):
        if self.orth_vec is None or self.orth_vec.size(0) != feats.size(1):
            self.orth_vec = generate_random_orthogonal_matrix(
                feats.size(1), self.num_tasks
            ).to(self.device)
        labels = labels.clamp(min=0, max=self.num_tasks - 1)
        targets = self.orth_vec[:, labels].t().to(feats.device)
        return self.dr_loss(feats, targets)

    def _category_to_index(self, categories):
        indices = []
        for cat in categories:
            if isinstance(cat, str) and cat.startswith('task'):
                idx = int(cat.replace('task', ''))
            elif cat == 'base':
                idx = 0
            else:
                idx = 0
            indices.append(idx)
        return torch.tensor(indices, device=self.device, dtype=torch.long)

    def _cache_current_batch(self, batch_dict):
        categories = batch_dict['category']
        helper = batch_dict.get('helper')
        batch_size = batch_dict['img'].size(0)
        for idx in range(batch_size):
            sample = {'category': categories[idx], 'helper': helper}
            for key in TRAIN_KEYS:
                value = batch_dict.get(key)
                sample[key] = None if value is None else value[idx].detach().cpu()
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

        for idx in chosen:
            sample = self.replay_memory[idx]
            stacked['category'].append(sample['category'])
            for key in TRAIN_KEYS:
                value = sample[key]
                if value is not None:
                    stacked[key].append(value)

        for key in TRAIN_KEYS:
            if stacked[key]:
                stacked[key] = torch.stack(stacked[key], dim=0).to(self.device)
            else:
                stacked[key] = None
        return stacked
