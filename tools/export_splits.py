"""Export the exact image lists used by the SSL runs, so non-USB baselines (CLIP zero-shot / linear probe, ported
official code) train and validate on the same images. For every setting it writes
  splits/<setting>_s<seed>/{lb,ulb,val}.txt        "<absolute image path>\t<label>"
  splits/<setting>_s<seed>/test_SEALED.txt         official test list (for the one final evaluation only)
built with the repository's own loaders (same val holdout, same labelled-index cache in code/data/*/labeled_idx).
usage: python tools/export_splits.py [--seed 0] [--settings cub_200,cars_196,...]"""
import argparse, os, sys, types
import numpy as np, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'code'))
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--settings', default='cub_200,cub_400,cub_1000,cars_196,cars_392,cars_980,aircraft_100,aircraft_200,'
                                      'aircraft_500,food_101,food_202,food_505,semiaves_3959')
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
a = ap.parse_args()
os.chdir(os.path.join(REPO, 'code'))
from semilearn.core.utils import get_dataset  # noqa: E402


def build(cfg, eval_split):
    d = yaml.safe_load(open(cfg).read().replace('__DATA__', a.data).replace('__WEIGHTS__', '.').replace('__NW__', '0'))
    d.setdefault('ulb_num_labels', None); d.setdefault('lb_imb_ratio', 1); d.setdefault('ulb_imb_ratio', 1)
    d['eval_split'] = eval_split
    if eval_split == 'test':
        d['seed'] = 10000 + int(d['seed'])      # exactly what train.py does for the sealed test (separate index cache)
    args = types.SimpleNamespace(**d)
    np.random.seed(args.seed)                  # train.py seeds numpy right before the labelled sampling
    return get_dataset(args, 'freematch', args.dataset, args.num_labels, args.num_classes, percentage=-1,
                       data_dir=args.data_dir, include_lb_to_ulb=True)


def dump(path, dset):
    with open(path, 'w') as f:
        for p, y in zip(dset.data, dset.targets):
            f.write(f'{os.path.abspath(p)}\t{int(y)}\n')


for s in a.settings.split(','):
    cfg = os.path.join(REPO, 'configs', f'zs3dino_last_{s}_s{a.seed}.yaml')
    o = os.path.join(REPO, 'splits', f'{s}_s{a.seed}'); os.makedirs(o, exist_ok=True)
    dv = build(cfg, 'val')
    dump(f'{o}/lb.txt', dv['train_lb']); dump(f'{o}/ulb.txt', dv['train_ulb']); dump(f'{o}/val.txt', dv['eval'])
    dt = build(cfg, 'test')
    dump(f'{o}/test_SEALED.txt', dt['eval'])
    print(f'{s}_s{a.seed}: lb {len(dv["train_lb"])} ulb {len(dv["train_ulb"])} val {len(dv["eval"])} test {len(dt["eval"])}')
