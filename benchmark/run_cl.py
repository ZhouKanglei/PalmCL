"""Run the continual learning baselines (baselines/models/*_hpe.py) on the MSRA 5-task protocol.

Data split, base checkpoint, optimizer, epochs, and evaluation are shared with train.py, so all methods are
directly comparable with Seq FT and JT. Each baseline keeps its own observe / begin_task / end_task logic and the
method-specific hyperparameters (configs/baselines/<model>.yaml).

The baseline models expect a HandModel with get_loss(...) and encode(...). HandAdapter wraps the
vanilla 21-joint HandDAGT so that get_loss is the same pose loss used by train.py; the teacher
arguments are ignored because MSRA hands are complete.
"""
import argparse
import importlib
import inspect
import json
import logging
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as C  # noqa: E402  (also puts HandDAGT on sys.path)

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
BASELINES_DIR = os.path.join(REPO, 'baselines')
CONFIGS = os.path.join(REPO, 'configs', 'baselines')
sys.path.insert(1, BASELINES_DIR)
from backbone import Backbone  # noqa: E402  (Backbone base: get_params / set_params / get_grads)

BASELINES = ['si_hpe', 'ewc_hpe', 'lwf_hpe', 'derpp_hpe', 'topic_hpe', 'nc_hpe', 'slca_hpe',
             'magr_hpe', 'asal_hpe', 'er_star_hpe', 'pro_nc_hpe']


class ClipAdamW(torch.optim.AdamW):
    """AdamW with the same gradient clipping as train.py, applied inside step()."""

    def step(self, closure=None):
        params = [p for g in self.param_groups for p in g['params'] if p.grad is not None]
        if params:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        return super().step(closure)


def make_opt(params, args):
    return ClipAdamW(params, lr=args.lr, betas=(0.5, 0.999), eps=1e-6, weight_decay=args.weight_decay)


class HandAdapter(nn.Module):
    """Vanilla HandDAGT exposing the HandModel interface of the baseline models."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.embed_adapter_fn = None
        self.outer_level_adapter_fn = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def set_embed_adapter(self, fn):
        self.embed_adapter_fn = fn

    def set_outer_level_adapter(self, fn):
        self.outer_level_adapter_fn = fn

    def encode(self, pc, feat, img, loader, center, M, cube, cam_para):
        latents, joints, pc1, feat1, img_xyz, pc_img_feat = self.base.encode(pc, feat, img, loader, center, M, cube, cam_para)
        if self.embed_adapter_fn is not None:
            latents = self.embed_adapter_fn(latents)
        return latents, joints, pc1, feat1, img_xyz, pc_img_feat

    def forward(self, pc, feat, img, loader, center, M, cube, cam_para):
        embed, joint, pc1, feat1, _, _ = self.encode(pc, feat, img, loader, center, M, cube, cam_para)
        for i in range(self.base.stacks):
            if self.outer_level_adapter_fn is not None:
                # vanilla HandDAGT has no level hierarchy, the joint embedding of each stack is the closest analogue
                embed = self.outer_level_adapter_fn(embed)
            embed = self.base.trans[i](joint, pc1, embed, feat1)
            joint = self.base.regress(embed)
        return joint

    def get_loss(self, pc, feat, img, loader, center, M, cube, cam_para, gt_xyz, *teacher):
        pred = self.forward(pc, feat, img, loader, center, M, cube, cam_para)
        return C.per_joint_loss(pred, gt_xyz).sum(1).mean()


class Net(Backbone):
    def __init__(self, hand):
        super().__init__()
        self.feature_extractor = hand
        self.regressor = nn.Identity()

    def forward(self, *inputs, **kwargs):
        return self.feature_extractor(*inputs, **kwargs)


class DatasetShim:
    """Minimal ContinualDataset surface used by the baselines."""

    def __init__(self, n_tasks, helper):
        self.N_TASKS = n_tasks
        self.i = -1
        self.train_loader = None
        self.helper = helper

    def get_category_helper(self, category, phase='train'):
        return self.helper

    def get_missing_joint_index(self, category):
        return None


def to_batch_dict(batch, category, helper):
    (image, points, label, center, transform, cube, camera, volume,
     t_image, t_points, t_center, t_transform, t_cube) = [b.cuda(non_blocking=True) for b in batch]
    return {'img': image, 'points': points, 'gt_xyz': label, 'joint_img': None, 'center': center, 'M': transform,
            'cube': cube, 'cam_para': camera, 'volume_length': volume, 'teacher_img': t_image,
            'teacher_pcl': t_points, 'teacher_center': t_center, 'teacher_M': t_transform, 'teacher_cube': t_cube,
            'category': [category] * image.size(0), 'helper': helper}


def resolve_class(name):
    # models/__init__.py lists the models directory relative to the working directory
    cwd = os.getcwd()
    os.chdir(BASELINES_DIR)
    try:
        mod = importlib.import_module('models.' + name)
    finally:
        os.chdir(cwd)
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if getattr(obj, 'NAME', None) == name and obj.__module__ == mod.__name__:
            return obj
    raise RuntimeError('model class not found for ' + name)


class _ArgsLoader(yaml.SafeLoader):
    """SafeLoader that maps python object tags (logger, torch.device, ...) in dumped args to None."""


_ArgsLoader.add_multi_constructor('tag:yaml.org,2002:python/', lambda loader, suffix, node: None)


def load_orig_args(name):
    """Method-specific hyperparameters of this baseline."""
    cfg = {}
    path = os.path.join(CONFIGS, name + '.yaml')
    if os.path.isfile(path):
        cfg = yaml.load(open(path), Loader=_ArgsLoader) or {}
    return {k: v for k, v in cfg.items() if v is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=BASELINES)
    ap.add_argument('--protocol', default='offline', choices=['offline', 'online'])
    ap.add_argument('--task_epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight_decay', type=float, default=0.1)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--minibatch_size', type=int, default=8)
    ap.add_argument('--buffer_size', type=int, default=100)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data_root', default='data/MSRA')  # cvpr15_MSRAHandGestureDB: P0..P8/<gesture>/
    ap.add_argument('--base_ckpt', default='checkpoints/base.pth')  # created by train.py
    ap.add_argument('--out', required=True)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--save_preds', action='store_true')  # per-stage test predictions for qualitative figures
    # 'final' keeps the weights after the last task, 'all' after every task
    ap.add_argument('--save_ckpt', default='final', choices=['none', 'final', 'all'])
    ap.add_argument('--alpha', type=float, default=None)  # NC orthogonal regularizer weight, None = config value
    cli = ap.parse_args()

    random.seed(cli.seed); np.random.seed(cli.seed); torch.manual_seed(cli.seed)
    os.makedirs(cli.out, exist_ok=True)
    logger = logging.getLogger(cli.model)
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    # method-specific hyperparameters, then the shared protocol on top
    orig = load_orig_args(cli.model)
    args = SimpleNamespace(**{k: v for k, v in orig.items() if not isinstance(v, dict)})
    for k in ('lr', 'weight_decay', 'batch_size', 'minibatch_size', 'buffer_size', 'seed'):
        setattr(args, k, getattr(cli, k))
    if cli.alpha is not None:
        args.alpha = cli.alpha
    args.n_tasks = len(C.TASK_SUBJECTS)
    args.n_epochs = 1 if cli.protocol == 'online' else cli.task_epochs
    args.output_device = 'cuda'
    args.logging = logger
    args.model = cli.model
    args.fewshot = False
    args.debug = cli.debug
    json.dump({'cli': vars(cli), 'model_args': {k: v for k, v in vars(args).items() if k != 'logging'}},
              open(os.path.join(cli.out, 'args.json'), 'w'), indent=2, default=str)

    base_train = C.build_samples(cli.data_root, C.BASE_SUBJECTS, 'train')
    base_test = C.build_samples(cli.data_root, C.BASE_SUBJECTS, 'test')
    task_train = [C.build_samples(cli.data_root, [s], 'train') for s in C.TASK_SUBJECTS]
    task_test = [C.build_samples(cli.data_root, [s], 'test') for s in C.TASK_SUBJECTS]
    if cli.debug:
        base_test = base_test[:128]
        task_train = [t[:128] for t in task_train]; task_test = [t[:64] for t in task_test]
    helper = C.MSRASubset(cli.data_root, base_test[:1], augment=False)
    test_sets_all = {'base': C.MSRASubset(cli.data_root, base_test, False)}
    for k in range(len(C.TASK_SUBJECTS)):
        test_sets_all['task{}'.format(k + 1)] = C.MSRASubset(cli.data_root, task_test[k], False)

    hand = C.HandModel(joints=21, stacks=3).cuda()
    if cli.base_ckpt and os.path.isfile(cli.base_ckpt):
        hand.load_state_dict(torch.load(cli.base_ckpt, map_location='cpu'))
    elif not cli.debug:
        raise FileNotFoundError(cli.base_ckpt)
    net = Net(HandAdapter(hand)).cuda()
    model_cls = resolve_class(cli.model)
    model = model_cls(net, None, args, None)
    if cli.model == 'slca_hpe':
        # the 10815-dim feature covariance is rank deficient (fewer samples than dimensions), so the 1e-6 ridge
        # only makes it positive definite in float64; same estimator and ridge, higher precision
        cov32 = torch.cov
        torch.cov = lambda x, **kw: cov32(x.double(), **kw)
        mvn = sys.modules['models.slca_hpe'].MultivariateNormal

        def mvn64(loc, cov):
            loc, cov = loc.double(), cov.double()
            try:
                return mvn(loc, cov)
            except torch.linalg.LinAlgError:  # very few samples (e.g. --debug): add ridge until it factorizes
                eye = torch.eye(cov.size(-1), dtype=cov.dtype, device=cov.device)
                for ridge in (1e-5, 1e-4, 1e-3, 1e-2):
                    try:
                        return mvn(loc, cov + ridge * eye)
                    except torch.linalg.LinAlgError:
                        pass
                raise
        sys.modules['models.slca_hpe'].MultivariateNormal = mvn64
    model.opt = make_opt([p for p in model.net.parameters() if p.requires_grad], args)
    model.to('cuda')
    dataset = DatasetShim(len(C.TASK_SUBJECTS), helper)
    dataset.data_root, dataset.base_samples = cli.data_root, base_train

    eval_args = SimpleNamespace(batch_size=cli.batch_size, workers=cli.workers)
    dump = {} if cli.save_preds else None
    results = {'0': C.evaluate(net.feature_extractor, helper, {'base': test_sets_all['base']}, eval_args, dump)}
    if dump is not None:
        np.savez_compressed(os.path.join(cli.out, 'preds_stage0.npz'), **dump)
    print(json.dumps({'stage': 0, 'results': results['0']}), flush=True)
    for t in range(len(C.TASK_SUBJECTS)):
        dataset.i = t
        train_ds = C.MSRASubset(cli.data_root, task_train[t], True)
        dataset.train_samples = task_train[t]
        loader = C.make_loader(train_ds, cli.batch_size, True, cli.workers)
        dataset.train_loader = loader
        category = 'task{}'.format(t + 1)
        # EWC and SLCA iterate dataset.train_loader themselves and parse batches as tuples (tensors + categories)
        model._prepare_batch_dict = lambda b, dataset=None, phase='train', c=category: to_batch_dict(b, c, helper)
        if hasattr(model, 'begin_task'):
            model.begin_task(dataset)
            # keep the shared optimizer even if begin_task rebuilt one
            model.opt = make_opt([p for p in model.net.parameters() if p.requires_grad], args)
        model.net.train()
        for ep in range(args.n_epochs):
            tot, nb = 0.0, 0
            for bi, batch in enumerate(loader):
                if cli.debug and bi >= 3:
                    break
                bd = to_batch_dict(batch, category, helper)
                loss = model.meta_observe(bd, bd['gt_xyz'], bd, ep, t)
                tot += float(loss) if loss is not None else 0.0
                nb += 1
            print(json.dumps({'task': t + 1, 'epoch': ep, 'loss': tot / max(1, nb)}), flush=True)
        if hasattr(model, 'end_task'):
            model.end_task(dataset)
        seen = {'base': test_sets_all['base']}
        for k in range(t + 1):
            seen['task{}'.format(k + 1)] = test_sets_all['task{}'.format(k + 1)]
        dump = {} if cli.save_preds else None
        results[str(t + 1)] = C.evaluate(net.feature_extractor, helper, seen, eval_args, dump)
        if dump is not None:
            np.savez_compressed(os.path.join(cli.out, 'preds_stage{}.npz'.format(t + 1)), **dump)
        if cli.save_ckpt == 'all' or (cli.save_ckpt == 'final' and t + 1 == len(C.TASK_SUBJECTS)):
            torch.save(model.state_dict(), os.path.join(cli.out, 'model_stage{}.pth'.format(t + 1)))
        print(json.dumps({'stage': t + 1, 'results': results[str(t + 1)]}), flush=True)
        json.dump({'task_k_results': results}, open(os.path.join(cli.out, 'final_results.json'), 'w'), indent=2)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
