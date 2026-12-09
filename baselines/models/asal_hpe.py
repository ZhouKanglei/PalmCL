# -*- coding: utf-8 -*-
"""HandDAGT HPE: ASAL 风格的随机采样回放 + adapter 正则。"""

import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel

TRAIN_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length', 'teacher_img', 'teacher_pcl', 'teacher_center',
    'teacher_M', 'teacher_cube'
]


class AsalHPE(ContinualModel):
    NAME = 'asal_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(AsalHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 AsalHPE。')

        self.lambda_adapter = getattr(args, 'lambda_adapter', 1.0)
        self.adapter_mode = getattr(args, 'adapter_mode', 'embed')
        self.buffer_capacity = getattr(args, 'buffer_size', 100)

        self.replay_memory = []
        self.current_task_cache = []
        self.buffer_stats = defaultdict(int)

        self.embed_adapter_head = None
        self.outer_adapter_heads = {}

    # ------------------------------------------------------------------
    # 训练入口
    # ------------------------------------------------------------------
    def observe(self, batch_dict, *args):
        # 兼容 meta_observe 的位置参数：(..., epoch, task)
        if len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        # 主损失：使用 HandDAGT 自身的 get_loss
        total_loss = self._compute_hand_loss(batch_dict, helper, use_adapter=False)
        # 额外特征损失：随机采样特征训练 adapter
        adapter_loss = self._compute_adapter_loss(batch_dict, helper)
        total_loss = total_loss + self.lambda_adapter * adapter_loss

        self.opt.zero_grad()
        total_loss.backward()
        self.opt.step()

        # 缓存当前 batch，用于 end_task 随机采样
        self._cache_current_batch(batch_dict)
        self._replay_step(task)

        return total_loss.item()

    # ------------------------------------------------------------------
    # 前向+Adapter Hook
    # ------------------------------------------------------------------
    def _forward_with_hooks(self, batch_dict, helper, mode='normal'):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        adapter_loss = torch.tensor(0.0, device=self.device)

        embed_hook = None
        outer_hook = None

        if self.adapter_mode in ('embed', 'both'):
            if mode == 'normal':
                def embed_hook(feats):
                    sampled = self._sample_feats(feats)
                    recon = self._transform_embed(sampled)
                    nonlocal adapter_loss
                    adapter_loss += F.mse_loss(recon, sampled.detach())
                    return feats
            elif mode == 'enhance':
                def embed_hook(feats):
                    return self._transform_embed(feats)

        if self.adapter_mode in ('outer', 'both'):
            if mode == 'normal':
                def outer_hook(feats):
                    sampled = self._sample_feats(feats)
                    recon = self._transform_outer(sampled)
                    nonlocal adapter_loss
                    adapter_loss += F.mse_loss(recon, sampled.detach())
                    return feats
            elif mode == 'enhance':
                def outer_hook(feats):
                    return self._transform_outer(feats)

        self.hand_model.set_embed_adapter(embed_hook)
        self.hand_model.set_outer_level_adapter(outer_hook)

        outputs = self.hand_model(pc, pc, img, helper, center, M, cube, cam_para)

        self.hand_model.set_embed_adapter(None)
        self.hand_model.set_outer_level_adapter(None)

        return outputs, adapter_loss

    def _compute_hand_loss(self, batch_dict, helper, use_adapter=False):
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

        if use_adapter:
            self.hand_model.set_embed_adapter(self._transform_embed)
            self.hand_model.set_outer_level_adapter(self._transform_outer)

        loss = self.hand_model.get_loss(
            pc, pc, img, helper, center, M, cube, cam_para,
            gt_xyz, teacher_pc, teacher_img, teacher_center, teacher_M, teacher_cube
        )

        if use_adapter:
            self.hand_model.set_embed_adapter(None)
            self.hand_model.set_outer_level_adapter(None)
        return loss

    def _compute_adapter_loss(self, batch_dict, helper):
        _, adapter_loss = self._forward_with_hooks(batch_dict, helper, mode='normal')
        return adapter_loss

    def _sample_feats(self, feats):
        # 按关节维度随机采样，降低 adapter 训练开销
        sample_num = getattr(self.args, 'adapter_sample_joints', 8)
        if feats.dim() != 3 or feats.size(-1) <= sample_num:
            return feats
        idx = torch.randperm(feats.size(-1), device=feats.device)[:sample_num]
        return feats.index_select(-1, idx)

    def _transform_embed(self, feats):
        b, c, j = feats.shape
        flat = feats.reshape(b, -1)
        dim = flat.size(1)
        if (self.embed_adapter_head is None or
                self.embed_adapter_head[0].in_features != dim):
            self.embed_adapter_head = nn.Sequential(
                nn.Linear(dim, dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim)
            ).to(self.device)
        recon = self.embed_adapter_head(flat).view_as(feats)
        return recon

    def _transform_outer(self, feats):
        b, c, j = feats.shape
        dim = c * j
        if dim not in self.outer_adapter_heads:
            self.outer_adapter_heads[dim] = nn.Sequential(
                nn.Linear(dim, dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim)
            ).to(self.device)
        flat = feats.reshape(b, -1)
        recon = self.outer_adapter_heads[dim](flat).view_as(feats)
        return recon

    # ------------------------------------------------------------------
    # 缓存与回放（随机采样）
    # ------------------------------------------------------------------
    def _cache_current_batch(self, batch_dict):
        categories = batch_dict['category']
        helper = batch_dict.get('helper')
        batch_size = batch_dict['img'].size(0)
        for idx in range(batch_size):
            sample = {'category': categories[idx], 'helper': helper}
            for key in TRAIN_KEYS:
                value = batch_dict.get(key)
                sample[key] = None if value is None else value[idx].detach().cpu()
            self.current_task_cache.append(sample)

    def end_task(self, dataset):
        if not self.current_task_cache:
            self.args.logging.info('当前任务无缓存样本，跳过。')
            return

        per_task = max(1, self.buffer_capacity // max(1, dataset.N_TASKS))
        chosen = random.sample(
            self.current_task_cache,
            min(per_task, len(self.current_task_cache))
        )
        for sample in chosen:
            self._push_to_buffer(sample)
        self.current_task_cache.clear()
        self._log_buffer_stats()

    def _push_to_buffer(self, sample):
        self.replay_memory.append(sample)
        self.buffer_stats[sample['category']] += 1

    def _log_buffer_stats(self):
        if not self.buffer_stats:
            return
        msg = ' | '.join(f"{k}:{v}" for k, v in self.buffer_stats.items())
        self.args.logging.info(f'Buffer stats -> {msg}')

    def _replay_step(self, task):
        if not self.replay_memory or task is None or task <= 0:
            return
        batch_size = self.args.minibatch_size
        indices = list(range(len(self.replay_memory)))
        random.shuffle(indices)
        batch_indices = indices[:min(batch_size, len(indices))]
        batch = self._build_replay_batch(batch_indices)
        helper = batch['helper']
        loss = self._compute_hand_loss(batch, helper, use_adapter=True)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def _build_replay_batch(self, indices):
        helper = self.replay_memory[indices[0]]['helper']
        stacked = {'category': [], 'helper': helper}
        for key in TRAIN_KEYS:
            stacked[key] = []

        for idx in indices:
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
