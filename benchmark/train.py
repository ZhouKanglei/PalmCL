"""Continual hand pose estimation on MSRA (subject-incremental) with HandDAGT.

Methods
  finetune   sequential fine-tuning (Seq FT)
  joint      joint training on base + all task data (upper bound)
  er         experience replay with random memory selection
The continual learning baselines run through run_cl.py, which shares this data split, base model,
and evaluation.

Protocol
  base task = subjects P0-P3, continual tasks = P4..P8 (one subject each, 5 tasks).
  Each gesture sequence is split temporally, first 80% frames for training, last 20% for testing.
  After every stage the model is evaluated on the test split of the base task and of all seen tasks.
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

HANDDAGT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'third_party', 'handdagt')
sys.path.insert(0, HANDDAGT)
from dataset import PairedMSRACropDataset  # noqa: E402
from network_handdagt import HandModel, smooth_l1_loss  # noqa: E402

GESTURES = ("1", "2", "3", "4", "5", "6", "7", "8", "9",
            "I", "IP", "L", "MP", "RP", "T", "TIP", "Y")
# MSRA joint order: wrist, index(mcp,pip,dip,tip), middle, ring, little, thumb(mcp,pip,dip,tip)
PALM = [0, 1, 5, 9, 13, 17]
FINGER = [j for j in range(21) if j not in PALM]
BASE_SUBJECTS = ['P0', 'P1', 'P2', 'P3']
TASK_SUBJECTS = ['P4', 'P5', 'P6', 'P7', 'P8']


# ----------------------------------------------------------------------------- data
def build_samples(root, subjects, split, test_ratio=0.2):
    samples = []
    for subject in subjects:
        for gesture in GESTURES:
            gdir = os.path.join(root, subject, gesture)
            jpath = os.path.join(gdir, 'joint.txt')
            if not os.path.isfile(jpath):
                continue
            joints = np.loadtxt(jpath, skiprows=1, dtype=np.float32).reshape(-1, 21, 3)
            joints[:, :, 2] *= -1
            cut = int(round(len(joints) * (1 - test_ratio)))
            frames = range(cut) if split == 'train' else range(cut, len(joints))
            for fi in frames:
                dpath = os.path.join(gdir, '{:06d}_depth.bin'.format(fi))
                if os.path.isfile(dpath):
                    samples.append((dpath, joints[fi], subject))
    return samples


class MSRASubset(PairedMSRACropDataset):
    """MSRA frames of given subjects, complete hands (no random edge crop)."""

    def __init__(self, root, samples, augment):
        # test_subject=0 with phase 'test' keeps the parent constructor cheap (one subject)
        super().__init__(root, 'test', test_subject=0, random_crop=False)
        self.phase = 'train' if augment else 'test'
        self.samples = list(samples)


def make_loader(ds, batch_size, shuffle, workers, infinite=False):
    if infinite:
        sampler = RandomSampler(ds, replacement=True, num_samples=10 ** 8)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=workers,
                          drop_last=True, persistent_workers=workers > 0)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      drop_last=shuffle)


# ----------------------------------------------------------------------------- model helpers
def unpack(batch):
    batch = [b.cuda(non_blocking=True) for b in batch[:8]]
    image, points, gt, center, transform, cube, camera, volume = batch
    return image, points.transpose(1, 2), gt.transpose(1, 2), center, transform, cube, camera, volume


def forward_embed(model, loader_obj, image, pc, center, transform, cube, camera):
    """HandDAGT forward that also returns the joint-wise embedding of the last stack (B, C, J)."""
    embed, joint, pc1, feat1, _, _ = model.encode(pc, pc, image, loader_obj, center, transform, cube, camera)
    for i in range(model.stacks):
        embed = model.trans[i](joint, pc1, embed, feat1)
        joint = model.regress(embed)
    return joint, embed


def per_joint_loss(pred, gt):
    """Smooth L1 summed over xyz, shape (B, J)."""
    return smooth_l1_loss(pred, gt, reduce=False)


@torch.no_grad()
def evaluate(model, loader_obj, test_sets, args, dump=None):
    """dump: optional dict filled with per-sample predictions (normalized crop space) and errors for figures."""
    model.eval()
    out = {}
    for name, ds in test_sets.items():
        dl = make_loader(ds, args.batch_size, False, args.workers)
        s_all = s_palm = s_fing = 0.0
        n = 0
        preds, errs = [], []
        for batch in dl:
            image, pc, gt, center, transform, cube, camera, volume = unpack(batch)
            pred = model(pc, pc, image, loader_obj, center, transform, cube, camera)
            err = torch.linalg.vector_norm(pred - gt, dim=1) * volume.view(-1, 1) / 2  # (B, J) mm
            s_all += err.mean(1).sum().item()
            s_palm += err[:, PALM].mean(1).sum().item()
            s_fing += err[:, FINGER].mean(1).sum().item()
            n += err.size(0)
            if dump is not None:
                preds.append(pred.transpose(1, 2).half().cpu().numpy()); errs.append(err.mean(1).cpu().numpy())
        out[name] = {'WorldError(mm)': s_all / n, 'PalmError(mm)': s_palm / n, 'FingerError(mm)': s_fing / n}
        if dump is not None:
            dump[name] = np.concatenate(preds); dump[name + '_err'] = np.concatenate(errs)
    model.train()
    return out


# ----------------------------------------------------------------------------- memory
class Memory:
    """Per-task equal quota of randomly selected samples (ER)."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.per_task = []  # list of (samples, scores)

    def add_task(self, samples):
        self.per_task.append(list(samples))

    def items(self):
        quota = self.capacity // max(1, len(self.per_task))
        kept = []
        for samples in self.per_task:
            rng = random.Random(len(samples))
            idx = rng.sample(range(len(samples)), min(quota, len(samples)))
            kept.extend(samples[i] for i in idx)
        return kept


# ----------------------------------------------------------------------------- training
def train_stage(model, prev_model, loader_obj, train_ds, memory, args, epochs, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.5, 0.999), eps=1e-6, weight_decay=args.weight_decay)
    # step decay for long stages (base / joint), constant lr for short continual stages
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(0.75 * epochs)), gamma=0.1) if epochs >= 10 and prev_model is None else None
    dl = make_loader(train_ds, args.batch_size, True, args.workers)
    mem_items = memory.items() if memory is not None else []
    replay = None
    if mem_items and args.method == 'er':
        mem_ds = MSRASubset(args.data_root, mem_items, augment=True)
        replay = iter(make_loader(mem_ds, args.replay_batch, True, max(1, args.workers // 2), infinite=True))
    model.train()
    for ep in range(epochs):
        t0, tot, nb = time.time(), 0.0, 0
        comp = {'cur': 0.0, 'replay': 0.0}
        for bi, batch in enumerate(dl):
            if args.debug and bi >= 3:
                break
            image, pc, gt, center, transform, cube, camera, _ = unpack(batch)
            pred = model(pc, pc, image, loader_obj, center, transform, cube, camera)
            lj = per_joint_loss(pred, gt)  # (B, J)
            loss = lj.sum(1).mean()
            comp['cur'] += loss.item()

            if replay is not None:
                rb = next(replay)
                r_image, r_pc, r_gt, r_center, r_transform, r_cube, r_camera, _ = unpack(rb)
                r_pred = model(r_pc, r_pc, r_image, loader_obj, r_center, r_transform, r_cube, r_camera)
                l_rep = per_joint_loss(r_pred, r_gt).sum(1).mean()
                comp['replay'] += l_rep.item()
                loss = loss + args.lambda_r * l_rep

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        if sched is not None:
            sched.step()
        print(json.dumps({'epoch': ep, 'loss': tot / max(1, nb), **{k: v / max(1, nb) for k, v in comp.items()}, 'sec': round(time.time() - t0, 1)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['finetune', 'joint', 'er'])
    ap.add_argument('--lambda_r', type=float, default=0.06)  # replay loss weight of ER
    ap.add_argument('--memory', type=int, default=100)
    ap.add_argument('--replay_batch', type=int, default=8)
    ap.add_argument('--protocol', default='offline', choices=['offline', 'online'])
    ap.add_argument('--task_epochs', type=int, default=15)
    ap.add_argument('--task_lr', type=float, default=1e-4)
    ap.add_argument('--base_epochs', type=int, default=30)
    ap.add_argument('--base_lr', type=float, default=1e-3)
    ap.add_argument('--base_ckpt', default='checkpoints/base.pth')  # trained on P0-P3 if missing
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--weight_decay', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data_root', default='data/MSRA')  # cvpr15_MSRAHandGestureDB: P0..P8/<gesture>/
    ap.add_argument('--out', required=True)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--save_preds', action='store_true')  # per-stage test predictions for qualitative figures
    # 'final' keeps the weights after the last task, 'all' after every task
    ap.add_argument('--save_ckpt', default='final', choices=['none', 'final', 'all'])
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, 'args.json'), 'w'), indent=2)
    epochs = 1 if args.protocol == 'online' else args.task_epochs

    base_train = build_samples(args.data_root, BASE_SUBJECTS, 'train')
    base_test = build_samples(args.data_root, BASE_SUBJECTS, 'test')
    task_train = [build_samples(args.data_root, [s], 'train') for s in TASK_SUBJECTS]
    task_test = [build_samples(args.data_root, [s], 'test') for s in TASK_SUBJECTS]
    if args.debug:
        base_train, base_test = base_train[:256], base_test[:128]
        task_train = [t[:256] for t in task_train]; task_test = [t[:128] for t in task_test]
    loader_obj = MSRASubset(args.data_root, base_test[:1], augment=False)
    test_sets_all = {'base': MSRASubset(args.data_root, base_test, False)}
    for k, s in enumerate(TASK_SUBJECTS):
        test_sets_all['task{}'.format(k + 1)] = MSRASubset(args.data_root, task_test[k], False)

    model = HandModel(joints=21, stacks=3).cuda()

    if args.method == 'joint':
        all_train = base_train + [x for t in task_train for x in t]
        train_stage(model, None, loader_obj, MSRASubset(args.data_root, all_train, True), None, args,
                    args.base_epochs, args.base_lr)
        res = evaluate(model, loader_obj, test_sets_all, args)
        json.dump({'joint': res}, open(os.path.join(args.out, 'final_results.json'), 'w'), indent=2)
        print(json.dumps(res), flush=True)
        return

    # base stage, shared across methods
    if os.path.isfile(args.base_ckpt) and not args.debug:
        model.load_state_dict(torch.load(args.base_ckpt, map_location='cpu'))
    else:
        train_stage(model, None, loader_obj, MSRASubset(args.data_root, base_train, True), None, args,
                    args.base_epochs, args.base_lr)
        if not args.debug:
            os.makedirs(os.path.dirname(args.base_ckpt), exist_ok=True)
            torch.save(model.state_dict(), args.base_ckpt)

    memory = Memory(args.memory) if args.method == 'er' else None
    if memory is not None:
        memory.add_task(base_train)

    dump = {} if args.save_preds else None
    results = {'0': evaluate(model, loader_obj, {'base': test_sets_all['base']}, args, dump)}
    if dump is not None:
        np.savez_compressed(os.path.join(args.out, 'preds_stage0.npz'), **dump)
    print(json.dumps({'stage': 0, 'results': results['0']}), flush=True)
    for t in range(len(TASK_SUBJECTS)):
        prev_model = copy.deepcopy(model).eval()
        for p in prev_model.parameters():
            p.requires_grad_(False)
        train_ds = MSRASubset(args.data_root, task_train[t], True)
        train_stage(model, prev_model, loader_obj, train_ds, memory, args, epochs, args.task_lr)
        if memory is not None:
            memory.add_task(task_train[t])
        seen = {'base': test_sets_all['base']}
        for k in range(t + 1):
            seen['task{}'.format(k + 1)] = test_sets_all['task{}'.format(k + 1)]
        dump = {} if args.save_preds else None
        results[str(t + 1)] = evaluate(model, loader_obj, seen, args, dump)
        if dump is not None:
            np.savez_compressed(os.path.join(args.out, 'preds_stage{}.npz'.format(t + 1)), **dump)
        if args.save_ckpt == 'all' or (args.save_ckpt == 'final' and t + 1 == len(TASK_SUBJECTS)):
            torch.save(model.state_dict(), os.path.join(args.out, 'model_stage{}.pth'.format(t + 1)))
        print(json.dumps({'stage': t + 1, 'results': results[str(t + 1)]}), flush=True)
        json.dump({'task_k_results': results}, open(os.path.join(args.out, 'final_results.json'), 'w'), indent=2)
        del prev_model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
