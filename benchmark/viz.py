"""Qualitative MSRA figure from the per-stage test predictions written with --save_preds.

  python benchmark/viz.py select FT_RUN CL_RUN                       samples that Seq FT forgets and CL_RUN keeps
  python benchmark/viz.py render FT_RUN CL_RUN OUT set:idx ...       one PNG per sample, method, and stage

The MSRA root is read from $MSRA_ROOT (default data/MSRA).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import train as C

ROOT = os.environ.get('MSRA_ROOT', 'data/MSRA')
SETS = ['base'] + ['task{}'.format(k + 1) for k in range(len(C.TASK_SUBJECTS))]
SUBJ = {'base': C.BASE_SUBJECTS, **{'task{}'.format(k + 1): [s] for k, s in enumerate(C.TASK_SUBJECTS)}}
# MSRA order: wrist, index, middle, ring, little, thumb (mcp, pip, dip, tip); one color per finger
CHAINS = [([0, 17, 18, 19, 20], (1.0, 0.0, 0.0)),        # thumb red
          ([0, 1, 2, 3, 4], (0.96, 0.94, 0.07)),          # index yellow
          ([0, 5, 6, 7, 8], (0.26, 1.0, 0.29)),           # middle green
          ([0, 9, 10, 11, 12], (0.0, 1.0, 1.0)),          # ring cyan
          ([0, 13, 14, 15, 16], (0.0, 0.0, 1.0))]         # little blue


def load(run, stage):
    return np.load(os.path.join(run, 'preds_stage{}.npz'.format(stage)))


def learned_stage(name):
    return 0 if name == 'base' else int(name[4:])


def select(ft, cl, top=6):
    last = len(C.TASK_SUBJECTS)
    fin_f, fin_o = load(ft, last), load(cl, last)
    tests = {n: C.build_samples(ROOT, SUBJ[n], 'test') for n in SETS[1:-1]}
    for name in SETS[1:-1]:
        st = learned_stage(name)
        lf, lo = load(ft, st)[name + '_err'], load(cl, st)[name + '_err']
        ff, fo = fin_f[name + '_err'], fin_o[name + '_err']
        # Seq FT forgets (final - learned large), the CL method stays close to its learned error and ends lower
        score = (ff - lf) - np.maximum(fo - lo, 0) - 0.5 * fo
        ok = (ff > fo + 3) & (lf < ff - 3)
        idx = np.argsort(-score * ok)[:top * 4]
        seen = set()
        print('==', name, 'n=%d' % len(ff))
        for i in idx:
            g = tests[name][i][0].split('/')[-2]
            if g in seen or not ok[i]:
                continue
            seen.add(g)
            print('  %s:%d gesture %-3s  SeqFT %.2f -> %.2f   CL %.2f -> %.2f' % (name, i, g, lf[i], ff[i], lo[i], fo[i]))
            if len(seen) >= top:
                break


def to_uv(ds, nl, item):
    center, transform, cube = item[3].numpy(), item[4].numpy(), item[5].numpy()
    uvd = ds.joint3DToImg(nl.astype(np.float32) * cube[2] / 2.0 + center)
    uv1 = np.concatenate([uvd[:, :2], np.ones((len(uvd), 1), np.float32)], 1)
    return (transform @ uv1.T).T[:, :2]


def hand_box(img, uv, margin=6):
    """Square crop around the hand pixels and the GT joints, shared by all images of a sample."""
    ys, xs = np.nonzero(img < 0.99)
    x0, x1 = min(xs.min(), uv[:, 0].min()), max(xs.max(), uv[:, 0].max())
    y0, y1 = min(ys.min(), uv[:, 1].min()), max(ys.max(), uv[:, 1].max())
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + margin
    return cx - half, cx + half, cy - half, cy + half


def draw(img, uv, path, box):
    fig = plt.figure(figsize=(1.6, 1.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap='gray', vmin=-1, vmax=1)
    for chain, col in CHAINS:
        ax.plot(uv[chain, 0], uv[chain, 1], '-', color=col, lw=1.6)
        ax.plot(uv[chain[1:], 0], uv[chain[1:], 1], 'o', color=col, ms=2.6, mec='none')
    ax.plot(uv[0, 0], uv[0, 1], 'o', color=(1.0, 0.0, 1.0), ms=3.6, mec='none')
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[3], box[2]); ax.axis('off')
    fig.savefig(path, dpi=200)
    plt.close(fig)


def render(ft, cl, out, specs):
    os.makedirs(out, exist_ok=True)
    last = len(C.TASK_SUBJECTS)
    for spec in specs:
        name, i = spec.split(':'); i = int(i)
        ds = C.MSRASubset(ROOT, C.build_samples(ROOT, SUBJ[name], 'test'), False)
        item = ds[i]
        img = item[8][0].numpy()  # complete depth crop, background 1
        tag = '{}_{:05d}'.format(name, i)
        gt_uv = to_uv(ds, item[2].numpy(), item)
        box = hand_box(img, gt_uv)
        draw(img, gt_uv, os.path.join(out, tag + '_gt.png'), box)
        for method, run in (('seqft', ft), ('cl', cl)):
            for st in sorted({learned_stage(name), last}):
                d = load(run, st)
                draw(img, to_uv(ds, d[name][i], item), os.path.join(out, '{}_{}_s{}.png'.format(tag, method, st)), box)
                print(tag, method, 'stage', st, 'err %.2f' % d[name + '_err'][i])


if __name__ == '__main__':
    if sys.argv[1] == 'select':
        select(sys.argv[2], sys.argv[3])
    else:
        render(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
