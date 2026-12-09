# -*- coding: utf-8 -*-
"""HandDAGT HPE: SLCA 风格的分布对齐策略。"""

import torch
import torch.nn.functional as F
from torch.distributions import MultivariateNormal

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


class SlcaHPE(ContinualModel):
    NAME = 'slca_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(SlcaHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 SlcaHPE。')

        self.mean_cov = []
        self.current_task = 0
        self.n_tasks = args.n_tasks + 1 if getattr(args, 'fewshot', False) else args.n_tasks
        self.num_sampled = getattr(args, 'slca_num_sampled', 20)

        self.feature_shape = None
        self.feat_dim = None
        self.target_dim = None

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

    def _extract_latents(self, batch_dict, helper):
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
        return latents

    def compute_mean_cov(self, dataset):
        all_features = []
        self.net.eval()
        for batch in dataset.train_loader:
            batch_dict = self._prepare_batch_dict(batch, dataset=dataset, phase='train')
            helper = batch_dict.get('helper')
            if helper is None:
                continue
            with torch.no_grad():
                latents = self._extract_latents(batch_dict, helper)
            gt_xyz = batch_dict['gt_xyz'].transpose(1, 2).contiguous()

            if self.feature_shape is None:
                self.feature_shape = latents.shape
                self.feat_dim = latents.numel() // latents.size(0)
                self.target_dim = gt_xyz.numel() // gt_xyz.size(0)

            feats_flat = latents.reshape(latents.size(0), -1).cpu()
            targets_flat = gt_xyz.reshape(gt_xyz.size(0), -1).cpu()
            all_features.append(torch.cat([feats_flat, targets_flat], dim=-1))

        if not all_features:
            return
        all_features = torch.cat(all_features, dim=0)
        mean_f = torch.mean(all_features, dim=0)
        cov_f = torch.cov(all_features.T) + torch.eye(mean_f.shape[-1]) * 1e-6
        self.mean_cov.append((mean_f, cov_f))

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

    def sample(self, num_sampled=20):
        sampled_data = []
        sampled_label = []

        for mean_f, cov_f in self.mean_cov:
            mean_f = mean_f.to(self.device)
            cov_f = cov_f.to(self.device)
            cov_f = cov_f + torch.eye(cov_f.shape[0], device=self.device) * 1e-6
            m = MultivariateNormal(mean_f, cov_f)
            sampled = m.sample(sample_shape=(num_sampled,))
            sampled_data.append(sampled[:, :self.feat_dim])
            sampled_label.append(sampled[:, self.feat_dim:])

        inputs = torch.cat(sampled_data, dim=0)
        targets = torch.cat(sampled_label, dim=0)

        perm = torch.randperm(inputs.size(0))
        return inputs[perm], targets[perm]

    def ca(self, num_sampled=20):
        if not self.mean_cov:
            return
        inputs, targets = self.sample(num_sampled=num_sampled)

        for _ in range(self.args.n_epochs):
            for i in range(0, inputs.size(0), num_sampled):
                inp = inputs[i:i + num_sampled]
                tgt = targets[i:i + num_sampled]
                inp = inp.float().to(self.device)
                tgt = tgt.float().to(self.device)

                inp_ = inp.reshape(-1, self.feature_shape[1], self.feature_shape[2]).contiguous()
                tgt_ = tgt.reshape(-1, 3, self.feature_shape[2]).contiguous()

                pred = self.hand_model.regress_1(inp_)
                loss = F.mse_loss(pred, tgt_)

                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

    def end_task(self, dataset):
        self.current_task += 1
        if self.current_task > 1:
            self.ca(num_sampled=self.num_sampled)
        self.compute_mean_cov(dataset)
