# -*- coding: utf-8 -*-
"""HandDAGT HPE: ER-STAR 风格的回放 + 参数扰动一致性约束。"""

import copy
import random
from collections import OrderedDict, defaultdict

import torch
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel

EPS = 1e-20

TRAIN_KEYS = [
    'img', 'points', 'gt_xyz', 'joint_img', 'center', 'M', 'cube', 'cam_para',
    'volume_length', 'teacher_img', 'teacher_pcl', 'teacher_center',
    'teacher_M', 'teacher_cube'
]


def diff_in_weights(model, proxy):
    with torch.no_grad():
        diff_dict = OrderedDict()
        model_state_dict = model.state_dict()
        proxy_state_dict = proxy.state_dict()
        for (old_k, old_w), (_new_k, new_w) in zip(
            model_state_dict.items(), proxy_state_dict.items()
        ):
            if len(old_w.size()) <= 1:
                continue
            if 'weight' in old_k:
                diff_dict[old_k] = new_w - old_w
        return diff_dict


def add_into_weights(model, diff, coeff=1.0):
    names_in_diff = diff.keys()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in names_in_diff:
                param.add_(coeff * diff[name])


def normalize(perturbations, weights):
    perturbations.mul_(weights.norm() / (perturbations.norm() + EPS))


def normalize_grad(weights, ref_weights):
    with torch.no_grad():
        for w, ref_w in zip(weights, ref_weights):
            if w.dim() <= 1:
                if w.grad is not None:
                    w.grad.data.fill_(0)
            elif w.grad is not None:
                normalize(w.grad.data, ref_w)


class PerturberHPE:
    def __init__(self, continual_model):
        self.hand_model = continual_model.hand_model
        self.device = continual_model.device
        self.steps = continual_model.args.p_steps
        self.lam = continual_model.args.p_lam
        self.gamma = continual_model.args.p_gamma
        self.diff = None

        self.proxy = copy.deepcopy(self.hand_model).to(self.device)

    def init_rand(self, model):
        with torch.no_grad():
            for w in model.parameters():
                if w.dim() <= 1:
                    continue
                w.add_(torch.randn_like(w) * torch.norm(w) * EPS)

    def _forward_joints(self, model, batch_dict, helper):
        img = batch_dict['img']
        points = batch_dict['points']
        center = batch_dict['center']
        M = batch_dict['M']
        cube = batch_dict['cube']
        cam_para = batch_dict['cam_para']

        pc = points.transpose(1, 2).contiguous()
        return model(pc, pc, img, helper, center, M, cube, cam_para)

    def perturb_model(self, batch_dict, helper):
        out_o = self._forward_joints(self.hand_model, batch_dict, helper).detach()
        self.proxy.load_state_dict(self.hand_model.state_dict())
        self.init_rand(self.proxy)
        self.proxy.train()

        pertopt = torch.optim.SGD(self.proxy.parameters(), lr=self.gamma / max(1, self.steps))
        for _ in range(self.steps):
            pertopt.zero_grad()
            proxy_out = self._forward_joints(self.proxy, batch_dict, helper)
            # maximize output discrepancy under normalized gradient updates
            loss = -F.smooth_l1_loss(proxy_out, out_o)
            loss.backward()
            normalize_grad(list(self.proxy.parameters()), list(self.hand_model.parameters()))
            pertopt.step()

        self.diff = diff_in_weights(self.hand_model, self.proxy)
        add_into_weights(self.hand_model, self.diff, coeff=1.0)
        return out_o

    def get_loss(self, batch_dict, helper):
        outs = self.perturb_model(batch_dict, helper)
        out_n = self._forward_joints(self.hand_model, batch_dict, helper)
        return self.lam * F.smooth_l1_loss(out_n, outs)

    def restore_model(self):
        if self.diff is not None:
            add_into_weights(self.hand_model, self.diff, coeff=-1.0)

    def __call__(self, batch_dict, helper):
        loss = self.get_loss(batch_dict, helper)
        loss.backward()
        self.restore_model()


class ErStarHPE(ContinualModel):
    NAME = 'er_star_hpe'
    COMPATIBILITY = ['domain-il']

    def __init__(self, backbone, loss, args, transform):
        super(ErStarHPE, self).__init__(backbone, loss, args, transform)
        self.hand_model = getattr(self.net, 'feature_extractor', None)
        if self.hand_model is None:
            raise RuntimeError('HandModel 未暴露，无法使用 ErStarHPE。')

        self.buffer_capacity = getattr(args, 'buffer_size', 100)
        self.replay_memory = []
        self.buffer_stats = defaultdict(int)
        self.num_seen_examples = 0

        self.perturber = PerturberHPE(self) if getattr(self.args, 'p_gamma', 0) > 0 else None

    def observe(self, batch_dict, *args, epoch=None, task=None):
        if task is None and len(args) >= 2:
            epoch = args[-2]
            task = args[-1]

        helper = batch_dict.get('helper')
        if helper is None:
            raise ValueError('batch_dict 缺少 helper。')

        self.opt.zero_grad()
        loss = self._compute_hand_loss(batch_dict, helper)

        if self.replay_memory and task:
            replay_batch = self._sample_replay_batch(self.args.minibatch_size)
            replay_helper = replay_batch['helper']
            loss = loss + self._compute_hand_loss(replay_batch, replay_helper)

        if self.perturber is not None:
            self.perturber(batch_dict, helper)

        loss.backward()
        self.opt.step()

        if epoch == 0:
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
