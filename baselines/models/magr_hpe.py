# -*- coding: utf-8 -*-
"""HandDAGT HPE: Magr 风格的特征回放 + 图正则策略。"""

import copy
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel
from utils.metrics import ListNetLoss


class MagrHPE(ContinualModel):
    NAME = 'magr_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(MagrHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 MagrHPE。')

        self.lambda1 = getattr(args, 'alpha', 1.0)
        self.lambda2 = getattr(args, 'beta', 1.0)
        self.buffer_capacity = getattr(args, 'buffer_size', 100)
        self.replay_memory = []
        self.buffer_stats = defaultdict(int)
        self.num_seen_examples = 0
        self.old_hand_model = None

        self.projector = None
        self.regressor_head = None
        self.graph_reg_loss = ListNetLoss()
        self._extra_params = set()

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        features = self._extract_features(batch_dict, helper)
        cur_err = self._compute_pred_error(batch_dict, helper).detach()
        loss_d_score = self._compute_hand_loss(batch_dict, helper)

        if self.replay_memory:
            with torch.no_grad():
                if self.old_hand_model is not None:
                    old_feats = self._extract_features(
                        batch_dict, helper, model=self.old_hand_model)
                else:
                    old_feats = features.detach()
            feats_hat = self._project_features(old_feats)
            loss_p_fea = F.mse_loss(feats_hat, features.detach())

            buf_feats, buf_gt, buf_err = self._sample_replay_features(
                self.args.minibatch_size)
            buf_feats_hat = self._project_features(buf_feats)
            # pred_joints = self._regress_features(buf_feats_hat)
            # loss_m_score = F.smooth_l1_loss(pred_joints, buf_gt.transpose(1, 2))

            joint_features = torch.cat([buf_feats_hat, features], dim=0)
            joint_labels = torch.cat([buf_err, cur_err], dim=0)
            loss_j_reg = self.graph_reg_loss(
                joint_features.reshape(joint_features.size(0), -1),
                joint_labels
            )

            loss = (loss_d_score +
                    self.lambda1 * loss_p_fea + self.lambda2 * loss_j_reg)
            # loss = (loss_d_score + loss_m_score +
            #         self.lambda1 * loss_p_fea + self.lambda2 * loss_j_reg)
        else:
            loss_d_reg = self.graph_reg_loss(
                features.reshape(features.size(0), -1),
                cur_err
            )
            loss = loss_d_score + loss_d_reg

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

    def _extract_features(self, batch_dict, helper, model=None):
        if model is None:
            model = self.hand_model
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        embed, _joints, _pc1, _feat1, _img_xyz, _pc_img_feat = model.encode(
            pc, pc, img, helper, center, M, cube, cam_para
        )
        return embed

    def _compute_pred_error(self, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']
        gt_xyz = batch_dict['gt_xyz']

        pc = points.transpose(1, 2).contiguous()
        preds = self.hand_model(pc, pc, img, helper, center, M, cube, cam_para)
        pred_xyz = preds.transpose(1, 2)
        diff = torch.norm(pred_xyz - gt_xyz, dim=-1)
        return diff.mean(dim=1, keepdim=True)

    def _project_features(self, feats):
        if self.projector is None or self.projector.in_channels != feats.size(1):
            self.projector = nn.Conv1d(
                feats.size(1), feats.size(1), kernel_size=1
            ).to(self.device)
            self._maybe_add_params(self.projector)
        return self.projector(feats)

    def _regress_features(self, feats):
        if self.regressor_head is None or self.regressor_head.in_channels != feats.size(1):
            self.regressor_head = nn.Conv1d(
                feats.size(1), 3, kernel_size=1
            ).to(self.device)
            self._maybe_add_params(self.regressor_head)
        return self.regressor_head(feats)

    def _maybe_add_params(self, module):
        params = [p for p in module.parameters() if id(p) not in self._extra_params]
        if not params:
            return
        self.opt.add_param_group({
            'params': params,
            'lr': self.args.lr,
            'weight_decay': self.args.weight_decay
        })
        for p in params:
            self._extra_params.add(id(p))

    def _cache_current_batch(self, batch_dict):
        categories = batch_dict['category']
        helper = batch_dict.get('helper')
        batch_size = batch_dict['img'].size(0)
        with torch.no_grad():
            feats = self._extract_features(batch_dict, helper).detach().cpu()
            err = self._compute_pred_error(batch_dict, helper).detach().cpu()
        gt_xyz = batch_dict['gt_xyz'].detach().cpu()
        for idx in range(batch_size):
            sample = {
                'category': categories[idx],
                'features': feats[idx],
                'gt_xyz': gt_xyz[idx],
                'err': err[idx]
            }
            self._reservoir_insert(sample)

    def end_task(self, dataset):
        # reservoir 采样已在线更新，此处仅输出统计
        self._log_buffer_stats()
        self.old_hand_model = copy.deepcopy(self.hand_model).to(self.device).eval()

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

    def _log_buffer_stats(self):
        if not self.buffer_stats:
            return
        msg = ' | '.join(f"{k}:{v}" for k, v in self.buffer_stats.items())
        self.args.logging.info(f'Buffer stats -> {msg}')

    def _sample_replay_features(self, size):
        size = min(size, len(self.replay_memory))
        chosen = random.sample(range(len(self.replay_memory)), size)
        feats = torch.stack(
            [self.replay_memory[idx]['features'] for idx in chosen], dim=0
        ).to(self.device)
        gt_xyz = torch.stack(
            [self.replay_memory[idx]['gt_xyz'] for idx in chosen], dim=0
        ).to(self.device)
        err = torch.stack(
            [self.replay_memory[idx]['err'] for idx in chosen], dim=0
        ).to(self.device)
        return feats, gt_xyz, err
