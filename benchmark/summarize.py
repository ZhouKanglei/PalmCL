"""Final-stage metrics of MSRA runs (Table IV).

E_ovr / E_finger / E_palm are averaged over all tasks after the last task. E_oft averages, over the first T-1 tasks,
the final error minus the best error at an earlier stage. Usage: python benchmark/summarize.py runs/*
"""
import json
import os
import sys


def stages(run):
    st, jt = {}, None
    for line in open(os.path.join(run, 'log.txt')):
        if line.startswith('{"stage"'):
            d = json.loads(line); st[d['stage']] = d['results']
        elif line.startswith('{"base"'):
            jt = json.loads(line)
    return st, jt


def main():
    print('%-28s %7s %7s %7s %7s' % ('run', 'E_ovr', 'E_fing', 'E_palm', 'E_oft'))
    for run in sys.argv[1:]:
        if not os.path.isfile(os.path.join(run, 'log.txt')):
            continue
        st, jt = stages(run)
        last = max(st) if st else None
        fin = jt if jt is not None else (st[last] if last else None)
        if fin is None:
            continue
        m = lambda key: sum(v[key] for v in fin.values()) / len(fin)
        oft = '--'
        if jt is None and last:
            ks = list(fin)[:-1]
            oft = '%7.3f' % (sum(fin[k]['WorldError(mm)'] - min(st[s][k]['WorldError(mm)'] for s in range(last) if k in st[s])
                                 for k in ks) / len(ks))
        print('%-28s %7.3f %7.3f %7.3f %7s' % (os.path.basename(run.rstrip('/')), m('WorldError(mm)'),
                                               m('FingerError(mm)'), m('PalmError(mm)'), oft))


if __name__ == '__main__':
    main()
