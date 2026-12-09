"""Offline check of a label-only rule for CrossPrior's teacher-space choice (CLIP vs foreign DINOv2).

For each setting (split of --seed, from tools/export_splits.py --seed):
  1. initial teacher = CLIP zero-shot on the unlabelled pool (same weights / prompt as the runs), Sinkhorn-balanced
     (zs_balance=1), pseudo labels = argmax, keep per class the above-median-confidence images (zs_filter=median);
  2. prototypes from those UNLABELLED pseudo labels only, in both spaces:
       CLIP:  normalise(t_c + mean CLIP emb of kept images)   (what refine_teacher does in CLIP space)
       DINO:  normalise(mean DINOv2-B emb of kept images)
  3. RULE (uses only the labelled images, which were not used to build the prototypes):
       labelled-set accuracy of each space's nearest-prototype classifier; choose DINO iff acc_dino_lb > acc_clip_lb.
  4. for checking only: the same two classifiers' accuracy on the unlabelled pool with its true labels.
usage (repo root, GPU): python tools/space_gate_offline.py [--settings cub_200,...] > outputs/space_gate_offline.tsv
"""
import argparse, os, sys, types
import torch, torch.nn.functional as F, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'code'))
os.chdir(os.path.join(REPO, 'code'))
from semilearn.algorithms.freematch.zs_match3 import zero_shot_probs, dino_embeddings, ZSMatch3  # noqa: E402
from semilearn.datasets import class_names_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--settings', default='cub_200,cub_400,cub_1000,cars_196,cars_392,cars_980,aircraft_100,aircraft_200,'
                                      'aircraft_500,food_101,food_202,food_505,semiaves_3959')
ap.add_argument('--seed', type=int, default=0)   # split seed (splits/<setting>_s<seed>, from tools/export_splits.py --seed)
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
a = ap.parse_args()
CACHE = {}


def read(p):
    xs, ys = [], []
    for line in open(p):
        x, y = line.rstrip('\n').split('\t'); xs.append(x); ys.append(int(y))
    return xs, torch.tensor(ys)


def emb(kind, paths, d, cn):
    key = (kind, d['dataset'])
    c = CACHE.setdefault(key, {})
    miss = [p for p in paths if p not in c]
    if miss:
        if kind == 'clip':
            _, e, T, _ = zero_shot_probs(miss, cn, d['zs_weights'], d['zs_prompt'], d['img_size'], d['crop_ratio'])
            CACHE[(kind, d['dataset'], 'T')] = T
        else:
            e = dino_embeddings(miss, name='dinov2_b')
        for p, v in zip(miss, e.float()):
            c[p] = v
    return torch.stack([c[p] for p in paths]).cuda()


print('setting\tseed\tn_lb\tclip_lb\tdino_lb\tchoose\tclip_ulb\tdino_ulb\tbetter_ulb\tagree\tdino_lbproto_val')
for s in a.settings.split(','):
    cfg = os.path.join(REPO, 'configs', f'zs3dino_last_{s}_s0.yaml')
    d = yaml.safe_load(open(cfg).read().replace('__DATA__', a.data).replace('__WEIGHTS__', a.weights).replace('__NW__', '0'))
    for arg in ZSMatch3.get_argument():   # algorithm defaults for keys the config leaves out
        d.setdefault(arg.name.lstrip('-'), arg.default)
    d['zs_weights'] = d['zs_weights'] if os.path.isabs(str(d['zs_weights'])) and os.path.exists(d['zs_weights']) \
        else os.path.join(a.weights, 'openai_clip_vit_b16_openclip.pt')
    cn = class_names_for(types.SimpleNamespace(**d)); cn = [cn[k] for k in sorted(cn)]
    sp = os.path.join(REPO, 'splits', f'{s}_s{a.seed}')
    lbx, lby = read(os.path.join(sp, 'lb.txt')); ux, uy = read(os.path.join(sp, 'ulb.txt'))
    lby, uy = lby.cuda(), uy.cuda()
    Ec_u, Ec_l = emb('clip', ux, d, cn), emb('clip', lbx, d, cn)
    T = CACHE[('clip', d['dataset'], 'T')].cuda().float()
    Ed_u, Ed_l = emb('dino', ux, d, cn), emb('dino', lbx, d, cn)
    C = T.shape[0]
    p0 = ZSMatch3.sinkhorn((100.0 * Ec_u @ T.T).softmax(-1)) if d.get('zs_balance', 0) else (100.0 * Ec_u @ T.T).softmax(-1)
    conf, pl = p0.max(1)
    Wc, Wd = F.normalize(T.clone(), dim=1), torch.zeros(C, Ed_u.shape[1], device=Ed_u.device)
    for c in range(C):
        sel = (pl == c).nonzero().squeeze(1)
        if sel.numel() == 0:
            continue
        keep = sel[conf[sel] >= conf[sel].median()]
        Wc[c] = F.normalize(F.normalize(T[c], dim=0) + F.normalize(Ec_u[keep].mean(0), dim=0), dim=0)
        Wd[c] = F.normalize(Ed_u[keep].mean(0), dim=0)
    acc = lambda E, W, y: ((E @ W.T).argmax(1) == y).float().mean().item() * 100
    cl, dl = acc(Ec_l, Wc, lby), acc(Ed_l, Wd, lby)
    cu, du = acc(Ec_u, Wc, uy), acc(Ed_u, Wd, uy)
    ch, bt = ('dino' if dl > cl else 'clip'), ('dino' if du > cu else 'clip')
    # reference baseline: frozen DINOv2-B nearest prototype built from the LABELLED images only, scored on val
    vx, vy = read(os.path.join(sp, 'val.txt')); vy = vy.cuda(); Ed_v = emb('dino', vx, d, cn)
    Wl = torch.zeros(C, Ed_l.shape[1], device=Ed_l.device).index_add_(0, lby, Ed_l)
    vl = acc(Ed_v, F.normalize(Wl, dim=1), vy)
    print(f'{s}\t{a.seed}\t{len(lbx)}\t{cl:.1f}\t{dl:.1f}\t{ch}\t{cu:.1f}\t{du:.1f}\t{bt}\t{int(ch == bt)}\t{vl:.1f}', flush=True)
