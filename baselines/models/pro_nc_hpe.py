# -*- coding: utf-8 -*-
"""HandDAGT HPE: ProNC 风格的渐进正交约束 + 蒸馏回放策略。"""

import copy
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
    return torch.tensor(orth_vec).float()


class ProNcHPE(ContinualModel):
    NAME = 'pro_nc_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(ProNcHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 ProNcHPE。')

        self.lambda1 = getattr(args, 'alpha', 1.0)
        self.lambda2 = getattr(args, 'beta', 1.0)
        self.buffer_capacity = getattr(args, 'buffer_size', 100)

        self.replay_memory = []
        self.buffer_stats = defaultdict(int)
        self.num_seen_examples = 0

        self.current_task = 0
        self.num_tasks = args.n_tasks + 1 if getattr(args, 'fewshot', False) else args.n_tasks
        self.active_classes = 1

        self.orth_vec = None
        self.dr_loss = DRLoss()
        self.prev_model = None

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        loss_d_score = self._compute_hand_loss(batch_dict, helper)
        cur_feats = self._extract_features_with_model(self.hand_model, batch_dict, helper)
        cur_labels = self._category_to_index(batch_dict['category'])

        loss = loss_d_score

        if self.replay_memory:
            replay_batch = self._sample_replay_batch(self.args.minibatch_size)
            replay_helper = replay_batch['helper']
            loss_m_score = self._compute_hand_loss(replay_batch, replay_helper)
            buf_feats = self._extract_features_with_model(self.hand_model, replay_batch, replay_helper)
            buf_labels = self._category_to_index(replay_batch['category'])

            joint_feats = torch.cat([buf_feats, cur_feats], dim=0)
            joint_labels = torch.cat([buf_labels, cur_labels], dim=0)
            loss_align = self._orth_reg_loss(joint_feats, joint_labels)
            loss = loss + loss_m_score + self.lambda1 * loss_align

            if self.prev_model is not None:
                loss_distill = self._distill_loss(batch_dict, helper)
                loss_distill = loss_distill + self._distill_loss(replay_batch, replay_helper)
                loss = loss + self.lambda2 * 0.5 * loss_distill
        elif self.prev_model is not None:
            loss = loss + self.lambda2 * self._distill_loss(batch_dict, helper)

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self._cache_current_batch(batch_dict)

        return loss.item()

    def end_task(self, dataset):
        self.current_task += 1
        self.active_classes = min(self.current_task + 1, self.num_tasks)
        self.prev_model = copy.deepcopy(self.hand_model).to(self.device).eval()

        if self.orth_vec is not None and self.orth_vec.size(1) < self.active_classes:
            self.orth_vec = None

        self.args.logging.info(
            f'ProNcHPE end_task -> current_task={self.current_task}, active_classes={self.active_classes}'
        )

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

        return self.hand_model.get_loss(
            pc, pc, img, helper, center, M, cube, cam_para,
            gt_xyz, teacher_pc, teacher_img, teacher_center, teacher_M, teacher_cube
        )

    def _extract_features_with_model(self, model, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        latents, _joints, _pc1, _feat1, _img_xyz, _pc_img_feat = model.encode(
            pc, pc, img, helper, center, M, cube, cam_para
        )
        return latents.reshape(latents.size(0), -1)

    def _orth_reg_loss(self, feats, labels):
        if self.orth_vec is None or self.orth_vec.size(0) != feats.size(1):
            self.orth_vec = generate_random_orthogonal_matrix(
                feats.size(1), self.active_classes
            ).to(self.device)

        labels = labels.clamp(min=0, max=self.active_classes - 1)
        targets = self.orth_vec[:, labels].t().to(feats.device)
        return self.dr_loss(feats, targets)

    def _distill_loss(self, batch_dict, helper):
        if self.prev_model is None:
            return torch.tensor(0.0, device=self.device)

        with torch.no_grad():
            old_feats = self._extract_features_with_model(self.prev_model, batch_dict, helper)
        new_feats = self._extract_features_with_model(self.hand_model, batch_dict, helper)

        old_feats = F.normalize(old_feats, dim=1)
        new_feats = F.normalize(new_feats, dim=1)
        cos = (old_feats * new_feats).sum(dim=1)
        return 0.5 * ((cos - 1.0) ** 2).mean()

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
