"""Evaluate ECOSNet predictions (J, F, J&F) with the DAVIS-2017 semi-supervised protocol.

The repo has no official evaluation script (GitHub issue #2), so this one re-implements the metrics of
davis2017-evaluation (Perazzi et al., CVPR 2016, ref. [58] in the paper):

  * targets  : every object id present in the first ground-truth frame (at most 10, like inference.py);
               inference.py writes label k for the k-th of these ids in increasing order.
  * frames   : the first frame (given) and the last frame are excluded, as in davis2017-evaluation;
               --keep-last keeps the last one.
  * J        : IoU; 1 when ground truth and prediction are both empty.
  * F        : boundary F-measure, tolerance ceil(0.008 * image diagonal) pixels.
  * summary  : mean over all objects of each object's frame mean; J&F = (J + F) / 2.
               "seq-avg" (objects averaged within a sequence first) is printed for reference.

Ground truth: <root>/<video>/event_label_format/*.png in the order of <root>/data.json.
Predictions : <results>/<video>/<i:05d>.png, as written by inference.py.
Subsets     : every <root>/event_*_test.txt other than --imset (EOS: camera / object moving scenes).

usage:
  python evaluate.py --root data/EventData --results outputs/official_EOS
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image


def seg2bmap(seg):
    """Boundary map of a binary mask (davis2017-evaluation `_seg2bmap`, same-size case)."""
    seg = seg.astype(bool)
    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def disk(radius):
    """Same structuring element as skimage.morphology.disk."""
    r = np.arange(-radius, radius + 1)
    x, y = np.meshgrid(r, r)
    return (x ** 2 + y ** 2 <= radius ** 2).astype(np.uint8)


def j_measure(pred, gt):
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def f_measure(pred, gt, bound_th=0.008):
    bound_pix = np.ceil(bound_th * np.linalg.norm(pred.shape))
    fg_b = seg2bmap(pred)
    gt_b = seg2bmap(gt)
    kernel = disk(bound_pix)
    fg_dil = cv2.dilate(fg_b.astype(np.uint8), kernel)
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), kernel)
    gt_match = gt_b * fg_dil
    fg_match = fg_b * gt_dil
    n_fg, n_gt = fg_b.sum(), gt_b.sum()
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1.0, 1.0
    else:
        precision, recall = fg_match.sum() / n_fg, gt_match.sum() / n_gt
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_png(path):
    return np.array(Image.open(path))


def evaluate_video(root, results, video, info, max_obj, keep_last):
    gt_files = info['event_label_format']
    n = len(gt_files)
    gt0 = load_png(os.path.join(root, gt_files[0]))
    obj_ids = [int(i) for i in np.unique(gt0) if i != 0][:max_obj]
    frames = list(range(1, n if keep_last else n - 1))
    if not obj_ids or not frames:
        print(f'  skip {video}: {len(obj_ids)} objects in the first frame, {len(frames)} frames to score')
        return []

    J = {o: [] for o in obj_ids}
    F = {o: [] for o in obj_ids}
    for i in frames:
        gt = load_png(os.path.join(root, gt_files[i]))
        pred = load_png(os.path.join(results, video, f'{i:05d}.png'))
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        for k, o in enumerate(obj_ids, start=1):
            g, p = gt == o, pred == k
            J[o].append(j_measure(p, g))
            F[o].append(f_measure(p, g))
    return [dict(video=video, object=o, J=float(np.mean(J[o])), F=float(np.mean(F[o])), frames=len(frames))
            for o in obj_ids]


def summarize(rows):
    if not rows:
        return None
    j = float(np.mean([r['J'] for r in rows]))
    f = float(np.mean([r['F'] for r in rows]))
    per_seq = {}
    for r in rows:
        per_seq.setdefault(r['video'], []).append((r['J'] + r['F']) / 2)
    return {'JF': (j + f) / 2, 'J': j, 'F': f, 'videos': len(per_seq), 'objects': len(rows),
            'JF_seq_avg': float(np.mean([np.mean(v) for v in per_seq.values()]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='dataset root containing data.json, e.g. data/EventData')
    ap.add_argument('--results', required=True, help='directory written by inference.py --results')
    ap.add_argument('--imset', default='event_test.txt', help='list of videos to evaluate (in --root)')
    ap.add_argument('--max-obj', type=int, default=10, help='inference.py keeps at most 10 objects')
    ap.add_argument('--keep-last', action='store_true', help='also score the last frame')
    ap.add_argument('--allow-missing', action='store_true', help='skip videos that have no predictions')
    args = ap.parse_args()

    with open(os.path.join(args.root, 'data.json')) as f:
        data = json.load(f)
    videos = read_list(os.path.join(args.root, args.imset))

    missing = [v for v in videos if not os.path.isdir(os.path.join(args.results, v))]
    if missing and not args.allow_missing:
        sys.exit(f'{len(missing)} of {len(videos)} videos have no predictions in {args.results} '
                 f'(first: {missing[:5]}); pass --allow-missing to skip them')
    videos = [v for v in videos if v not in missing]

    rows = []
    for idx, v in enumerate(videos, 1):
        rows += evaluate_video(args.root, args.results, v, data[v], args.max_obj, args.keep_last)
        print(f'\r  evaluated {idx}/{len(videos)} videos', end='', flush=True)
    print()

    subsets = {'overall': set(videos)}
    for path in sorted(glob.glob(os.path.join(args.root, 'event_*_test.txt'))):
        name = os.path.basename(path)
        if name != args.imset:
            subsets[name[len('event_'):-len('_test.txt')]] = set(read_list(path)) & set(videos)

    summary = {}
    print(f'{"subset":<10}{"videos":>7}{"objects":>8}{"J&F":>8}{"J":>8}{"F":>8}{"J&F seq-avg":>13}')
    for name, vids in sorted(subsets.items(), key=lambda kv: kv[0] == 'overall'):
        s = summarize([r for r in rows if r['video'] in vids])
        if s is None:
            continue
        summary[name] = s
        print(f'{name:<10}{s["videos"]:>7}{s["objects"]:>8}{s["JF"]:>8.3f}{s["J"]:>8.3f}{s["F"]:>8.3f}'
              f'{s["JF_seq_avg"]:>13.3f}')

    protocol = {'first_frame': 'excluded', 'last_frame': 'kept' if args.keep_last else 'excluded',
                'max_obj': args.max_obj, 'imset': args.imset, 'missing_videos': missing}
    with open(os.path.join(args.results, 'eval_summary.json'), 'w') as f:
        json.dump({'protocol': protocol, 'summary': summary}, f, indent=2)
    with open(os.path.join(args.results, 'eval_per_object.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['video', 'object', 'J', 'F', 'frames'])
        w.writeheader()
        w.writerows(rows)
    print(f'saved {os.path.join(args.results, "eval_summary.json")} and eval_per_object.csv')


if __name__ == '__main__':
    main()
