# -*- coding: utf-8 -*-
"""HandDAGT HPE: Topic 风格的特征对齐 + Triplet 正则策略。"""

import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel
from utils.metrics import TripletLoss

TRAIN_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length', 'teacher_img', 'teacher_pcl', 'teacher_center',
    'teacher_M', 'teacher_cube'
]


def loss_fn_disG(f1, f2, weight=1.0):
    f1 = f1 / (torch.norm(f1, dim=-1, keepdim=True))
    f2 = f2 / (torch.norm(f2, dim=-1, keepdim=True))
    similar = torch.sum(f1 * f2, dim=-1)
    dist = (1 - similar) * weight
    return torch.mean(dist)


class TopicHPE(ContinualModel):
    NAME = 'topic_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(TopicHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 TopicHPE。')

        self.buffer_capacity = getattr(args, 'buffer_size', 100)
        self.replay_memory = []
        self.buffer_stats = defaultdict(int)
        self.num_seen_examples = 0

        self.mml_loss = TripletLoss()

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        loss = self._compute_hand_loss(batch_dict, helper)
        features = self._extract_features(batch_dict, helper)

        if self.replay_memory:
            replay_batch, buf_feats, buf_task_labels = self._sample_replay_batch(
                self.args.minibatch_size
            )
            replay_helper = replay_batch['helper']
            buf_feats = buf_feats.to(self.device)
            buf_task_labels = buf_task_labels.to(self.device)

            buff_features = self._extract_features(replay_batch, replay_helper)
            loss_al = loss_fn_disG(buff_features, buf_feats) + F.mse_loss(
                buff_features, buf_feats
            )

            cur_task_label = torch.full(
                (features.size(0), 1),
                float(task + 1 if task is not None else 0),
                device=self.device
            )
            all_inputs = torch.cat([features, buf_feats], dim=0)
            all_targets = torch.cat([cur_task_label, buf_task_labels], dim=0)
            if torch.unique(all_targets).numel() >= 2:
                loss_mml = self.mml_loss(all_inputs, all_targets)
                loss = loss + loss_al + loss_mml
            else:
                loss = loss + loss_al

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self._cache_current_batch(batch_dict, features, task)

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
        return latents.reshape(latents.size(0), -1)

    def _cache_current_batch(self, batch_dict, features, task):
        categories = batch_dict['category']
        helper = batch_dict.get('helper')
        batch_size = features.size(0)
        task_label = float(task + 1 if task is not None else 0)
        for idx in range(batch_size):
            sample = {
                'category': categories[idx],
                'helper': helper,
                'features': features[idx].detach().cpu(),
                'task_label': torch.tensor([task_label])
            }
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

        feats = []
        task_labels = []
        for idx in chosen:
            sample = self.replay_memory[idx]
            stacked['category'].append(sample['category'])
            feats.append(sample['features'])
            task_labels.append(sample['task_label'])
            for key in TRAIN_KEYS:
                value = sample[key]
                if value is not None:
                    stacked[key].append(value)

        for key in TRAIN_KEYS:
            if stacked[key]:
                stacked[key] = torch.stack(stacked[key], dim=0).to(self.device)
            else:
                stacked[key] = None

        feats = torch.stack(feats, dim=0).to(self.device)
        task_labels = torch.stack(task_labels, dim=0).to(self.device)
        return stacked, feats, task_labels
