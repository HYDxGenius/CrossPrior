"""IJCV figures from final checkpoints (A1 TokenCAM, A5 feature discriminability, A8 CUB part localisation).

  dump  (GPU or CPU) per setting: seed-0 split built exactly as training (eval_split=val). For every run whose
        model_best.pth is found under --ckpt_roots: EMA weights, evaluation transform; on the validation images:
        softmax top-5, pre-head feature, TokenCAM of the ground-truth class (classifier applied to every final patch
        token, 14x14); on a fixed random subset of the unlabelled pool (true labels used for offline diagnostics only):
        pre-head feature and prediction. Writes outputs/ijcv_vis/<setting>__meta.npz and <setting>__<run>.npz.
        The sealed test split is never built.
  a1    (CPU) Fig_TokenCAM_Comparison from the dumps (+ the full candidate pool and the selection rule as json).
  a5    (CPU) Fig_Feature_Discriminability + csv (leave-one-out class centres, margins, silhouette, kNN accuracy).
  a8    (CPU) Fig_Part_Localization_Analysis + csv (CUB boxes / parts mapped into the evaluation crop).
usage: python tools/ijcv_vis.py dump --settings cub_200 --runs fm_last,svb_last,zs3bal_last,zs3dino_last,zs3auto_last
"""
import argparse, collections, json, math, os, sys, types
import numpy as np, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'outputs', 'ijcv_vis')
NAME = {'fm_last': 'FreeMatch', 'svb_last': 'SemiVisBooster', 'zs3bal_last': 'Fixed CLIP',
        'zs3dino_last': 'Fixed DINOv2', 'zs3auto_last': 'CrossPrior'}
DNAME = {'cub': 'CUB-200-2011', 'cars': 'Stanford Cars', 'aircraft': 'FGVC-Aircraft', 'semiaves': 'Semi-Aves', 'food': 'Food-101'}
OK, BAD = '#2ca02c', '#d62728'
# categorical palette, fixed order (validated: lightness, chroma, adjacent CVD separation); CrossPrior = red
COL = {'fm_last': '#257de0', 'svb_last': '#f2a600', 'zs3bal_last': '#00b894', 'zs3dino_last': '#6a4ce2', 'zs3auto_last': '#ec4647'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['dump', 'gallery', 'combo', 'a1', 'a5', 'a8'])
ap.add_argument('--picks', default='')   # a1: cub_200:3+7,cars_196:0 = gallery ranks to show (default: top ranks)
ap.add_argument('--n_gallery', type=int, default=24)
ap.add_argument('--rows', default='')   # combo: gallery ranks to keep, e.g. 2,3,4,5,6 (default 0..n_gallery-1); row numbers hidden
ap.add_argument('--fs', type=float, default=0)   # combo: method-label font size (default 4.6; >0 also wraps names to two lines)
ap.add_argument('--settings', default='cub_200')
ap.add_argument('--runs', default='fm_last,svb_last,zs3bal_last,zs3dino_last,zs3auto_last')
ap.add_argument('--ckpt_roots', default=os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench'))
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
ap.add_argument('--device', default='cuda')
ap.add_argument('--max_ulb', type=int, default=8000)
ap.add_argument('--per_set', type=int, default=4)
ap.add_argument('--out_tag', default='')
ap.add_argument('--ckpt_seed', type=int, default=0)   # dump: load <run>_<set>_s<ckpt_seed> weights; data split stays s0
a = ap.parse_args()
RUNS = a.runs.split(',')
os.makedirs(os.path.join(OUT, 'figs'), exist_ok=True)


def key(p):  # site-independent image id: last three path components
    return '/'.join(str(p).replace('\\', '/').split('/')[-3:])


def cfg(r, s):
    d = yaml.safe_load(open(os.path.join(REPO, 'configs', f'{r}_{s}_s0.yaml')).read()
                       .replace('__DATA__', a.data).replace('__WEIGHTS__', a.weights).replace('__NW__', '4'))
    d.setdefault('ulb_num_labels', None); d.setdefault('lb_imb_ratio', 1); d.setdefault('ulb_imb_ratio', 1)
    d['eval_split'] = 'val'
    return d


def ckpt(r, s):
    for root in a.ckpt_roots.split(':'):
        p = os.path.join(root, f'{r}_{s}_s{a.ckpt_seed}', 'model_best.pth')
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p


def save(fig, name):
    o = os.path.join(OUT, 'figs', name + a.out_tag)
    fig.savefig(o + '.pdf'); fig.savefig(o + '.png', dpi=600)
    print('fig', o + '.{pdf,png}', flush=True)


# ------------------------------------------------------------------------------------------------------------ dump
def dump():
    import torch
    sys.path.insert(0, os.path.join(REPO, 'code')); os.chdir(os.path.join(REPO, 'code'))
    from semilearn.core.utils import get_dataset, get_data_loader
    from semilearn.datasets import class_names_for
    from semilearn.nets import clip_vit_base_patch16_224_last
    dev = a.device
    for s in a.settings.split(','):
        d = cfg('zs3auto_last', s); args = types.SimpleNamespace(**d); np.random.seed(args.seed)
        ds = get_dataset(args, 'freematch', args.dataset, args.num_labels, args.num_classes, percentage=-1,
                         data_dir=args.data_dir, include_lb_to_ulb=True)
        ev, ulb = ds['eval'], ds['train_ulb']
        vp, vy = np.array(ev.data), np.asarray(ev.targets)
        up_all, uy_all = np.array(ulb.data), np.asarray(ulb.targets)
        sel = np.sort(np.random.RandomState(0).choice(len(up_all), min(len(up_all), a.max_ulb), replace=False))
        up, uy = up_all[sel], uy_all[sel]
        cn = class_names_for(args)
        np.savez_compressed(os.path.join(OUT, f'{s}__meta.npz'), val_paths=vp, val_key=np.array([key(p) for p in vp]),
                            val_y=vy, ulb_paths=up, ulb_key=np.array([key(p) for p in up]), ulb_y=uy,
                            names=np.array([cn[k] for k in sorted(cn)]))
        ev2 = ds['eval'].__class__.__new__(ds['eval'].__class__); ev2.__dict__.update(ev.__dict__)
        ev2.data, ev2.targets = up, uy
        dlv = get_data_loader(args, ev, 64, data_sampler=None, num_workers=4, drop_last=False)
        dlu = get_data_loader(args, ev2, 64, data_sampler=None, num_workers=4, drop_last=False)
        for r in RUNS:
            p = ckpt(r, s)
            if p is None:
                print(f'# skip {s} {r}: no checkpoint here', flush=True); continue
            cn_ = f'{r}_{s}_s{a.ckpt_seed}.yaml'; cp = os.path.join(REPO, 'configs', cn_)
            rc = yaml.safe_load(open(cp if os.path.exists(cp) else os.path.join(REPO, 'configs_site', cn_)))
            kw = {'vt_proj': rc['vt_proj'], 'text_embed_dim': int(rc.get('text_embed_dim', 512))} if rc.get('vt_proj') else {}
            net = clip_vit_base_patch16_224_last(num_classes=int(d['num_classes']), **kw)
            sd = torch.load(p, map_location='cpu', weights_only=False)['ema_model']
            net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=True)
            net = net.to(dev).eval()
            res = collections.defaultdict(list)
            amp = torch.autocast('cuda', dtype=torch.float16) if dev.startswith('cuda') else torch.autocast('cpu', enabled=False)
            with torch.no_grad(), amp:
                for b in dlv:
                    x, y = b['x_lb'].to(dev), b['y_lb'].to(dev)
                    o = net(x); pr = o['logits'].float().softmax(-1); t5 = pr.topk(5, 1)
                    z = net.extract(x)[:, 1:]
                    tok = net.head(net.fc_norm(z)).float()                      # [B, 196, C]
                    cam = tok.gather(2, y[:, None, None].expand(-1, tok.shape[1], 1))[..., 0]
                    res['val_top5'].append(t5.indices.cpu()); res['val_top5p'].append(t5.values.cpu())
                    res['val_feat'].append(o['feat'].float().cpu()); res['val_cam'].append(cam.cpu())
                for b in dlu:
                    o = net(b['x_lb'].to(dev))
                    res['ulb_feat'].append(o['feat'].float().cpu()); res['ulb_pred'].append(o['logits'].argmax(1).cpu())
            out = {k: torch.cat(v).numpy() for k, v in res.items()}
            n = int(round(math.sqrt(out['val_cam'].shape[1])))
            out['val_cam'] = out['val_cam'].reshape(-1, n, n).astype(np.float16)
            for k in ('val_feat', 'ulb_feat', 'val_top5p'):
                out[k] = out[k].astype(np.float16)
            out['ckpt'] = np.array(p)
            np.savez_compressed(os.path.join(OUT, f'{s}__{r}.npz'), **out)
            print(f'dump {s} {r}: val {len(vp)} ulb {len(up)} val-acc(diag) '
                  f'{(out["val_top5"][:, 0] == vy).mean():.4f}', flush=True)
            del net
            if dev.startswith('cuda'):
                torch.cuda.empty_cache()


def load(s):
    m = dict(np.load(os.path.join(OUT, f'{s}__meta.npz'), allow_pickle=False))
    R = {}
    for r in RUNS:
        f = os.path.join(OUT, f'{s}__{r}.npz')
        if os.path.exists(f):
            R[r] = dict(np.load(f, allow_pickle=False))
    return m, R


def find_img(p):
    p = str(p)
    if os.path.exists(p):
        return p
    k = key(p)
    for root, _, files in os.walk(a.data, followlinks=True):
        if os.path.basename(k) in files and root.replace('\\', '/').endswith('/'.join(k.split('/')[:-1])):
            return os.path.join(root, os.path.basename(k))
    raise FileNotFoundError(p)


def crop(p, isz=224, cr=0.875):
    from PIL import Image
    im = Image.open(find_img(p)).convert('RGB'); W0, H0 = im.size; r = math.floor(int(isz / cr))
    sc = r / min(W0, H0); nw, nh = (r, round(H0 * r / W0)) if W0 <= H0 else (round(W0 * r / H0), r)
    im = im.resize((nw, nh), Image.BILINEAR); l, t = (nw - isz) // 2, (nh - isz) // 2
    return np.asarray(im.crop((l, t, l + isz, t + isz))), (nw / W0, nh / H0, l, t)


def short(n, k=18):
    n = str(n).replace('_', ' ')
    n = n.split('.', 1)[1] if n[:3].isdigit() and '.' in n[:5] else n
    return n if len(n) <= k else n[:k - 1] + '…'


# ------------------------------------------------------------------------------------------------------------- style
def mpl():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans',
                         'axes.linewidth': 0.6, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'axes.titlesize': 7, 'axes.titleweight': 'bold', 'legend.frameon': False})
    return plt


def clean(ax, grid='x'):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)


def norm01(c):
    c = np.asarray(c, np.float32); return (c - c.min()) / (c.max() - c.min() + 1e-8)


def focus(c):
    """entropy of the normalised positive map (lower = more concentrated)"""
    p = np.clip(norm01(c), 0, None).ravel() ** 2; p = p / (p.sum() + 1e-8)
    return float(-(p * np.log(p + 1e-12)).sum())


# ------------------------------------------------------------------------------------------------------------- CAM
def ranked(s):
    """Candidates: CrossPrior right and at least one SSL baseline wrong; ranked by how much more concentrated CrossPrior's
    TokenCAM is than the baselines' (mean baseline entropy - CrossPrior entropy). Rule recorded in the gallery json."""
    m, R = load(s); rr = [r for r in RUNS if r in R]; y = m['val_y']
    ok = {r: R[r]['val_top5'][:, 0] == y for r in rr}
    base = [r for r in ('fm_last', 'svb_last') if r in rr]
    cand = np.where(ok['zs3auto_last'] & np.any([~ok[r] for r in base], 0))[0]
    sc = [(np.mean([focus(R[r]['val_cam'][i]) for r in base]) - focus(R['zs3auto_last']['val_cam'][i]), int(i)) for i in cand]
    return m, R, rr, [i for _, i in sorted(sc, reverse=True)], dict(sorted([(i, v) for v, i in sc]))


def cam_grid(fig, blocks, rr, x0, y0, cw, gap, W, H, label=True):
    from matplotlib.patches import Rectangle
    r = 0
    for lab, m, R, idx in blocks:
        for q, i in enumerate(idx):
            img, _ = crop(m['val_paths'][i]); top = y0 - r * (cw + gap)
            if label and q == 0:
                fig.text((x0 - 0.06) / W, (top - cw * len(idx) / 2 - gap * (len(idx) - 1) / 2) / H, lab, rotation=90,
                         ha='right', va='center', fontsize=7, color=INK)
            for j in range(len(rr) + 1):
                ax = fig.add_axes([(x0 + j * (cw + gap)) / W, (top - cw) / H, cw / W, cw / H])
                ax.imshow(img); ax.set_axis_off()
                if j:
                    k = rr[j - 1]
                    ax.imshow(norm01(R[k]['val_cam'][i]), cmap='jet', alpha=0.5, extent=(-0.5, 223.5, 223.5, -0.5),
                              interpolation='bicubic', vmin=0, vmax=1)
                    good = int(R[k]['val_top5'][i, 0]) == int(m['val_y'][i])
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, clip_on=False,
                                           lw=1.6 if k == 'zs3auto_last' else 1.0, edgecolor=OK if good else BAD))
            r += 1


def gallery():
    plt = mpl(); out = {}
    for s in a.settings.split(','):
        m, R, rr, order, score = ranked(s); top = order[:a.n_gallery]
        out[s] = dict(n_candidates=len(order), ranked=[dict(rank=k, key=str(m['val_key'][i]), index=i, score=round(score[i], 4))
                                                       for k, i in enumerate(order)])
        cw, gap, lab = 0.62, 0.03, 0.28; ncol = 2; per = (len(top) + ncol - 1) // ncol
        W = lab + ncol * ((len(rr) + 1) * (cw + gap) + 0.25); H = 0.25 + per * (cw + gap)
        fig = plt.figure(figsize=(W, H))
        for c in range(ncol):
            x0 = lab + c * ((len(rr) + 1) * (cw + gap) + 0.25)
            for j, n in enumerate(['Input'] + [NAME[r] for r in rr]):
                fig.text((x0 + j * (cw + gap) + cw / 2) / W, (H - 0.1) / H, n, ha='center', fontsize=5.5, color=INK,
                         weight='bold' if j and rr[j - 1] == 'zs3auto_last' else 'normal')
            for q, i in enumerate(top[c * per:(c + 1) * per]):
                k = c * per + q
                fig.text((x0 - 0.04) / W, (H - 0.25 - q * (cw + gap) - cw / 2) / H, f'#{k}', ha='right', va='center', fontsize=6)
                cam_grid(fig, [('', m, R, [i])], rr, x0, H - 0.25 - q * (cw + gap), cw, gap, W, H, label=False)
        o = os.path.join(OUT, 'figs', f'Gallery_TokenCAM_{s}{a.out_tag}')
        fig.savefig(o + '.png', dpi=200); fig.savefig(o + '.pdf'); plt.close(fig); print('gallery', o, flush=True)
    json.dump({'rule': 'candidates = CrossPrior right and >= 1 SSL baseline wrong (val split); rank = mean baseline TokenCAM '
                       'entropy - CrossPrior TokenCAM entropy (maps min-max normalised, squared)', 'settings': out},
              open(os.path.join(OUT, f'gallery_tokencam{a.out_tag}.json'), 'w'), indent=1)


def a1():
    plt = mpl(); picks = {}
    for kv in filter(None, a.picks.split(',')):
        k, v = kv.split(':'); picks[k] = [int(x) for x in v.split('+')]
    blocks = []
    for s in a.settings.split(','):
        m, R, rr, order, _ = ranked(s)
        blocks.append((DNAME[s.split('_')[0]], m, R, [order[k] for k in picks.get(s, [0])]))
    nrow = sum(len(b[3]) for b in blocks); cw, gap, lab = 1.05, 0.035, 0.22
    W = lab + (len(rr) + 1) * (cw + gap); H = 0.2 + nrow * (cw + gap)
    fig = plt.figure(figsize=(W, H))
    for j, n in enumerate(['Input'] + [NAME[r] for r in rr]):
        fig.text((lab + j * (cw + gap) + cw / 2) / W, (H - 0.09) / H, n, ha='center', va='center', fontsize=7, color=INK,
                 weight='bold' if j and rr[j - 1] == 'zs3auto_last' else 'normal')
    cam_grid(fig, blocks, rr, lab, H - 0.2, cw, gap, W, H)
    json.dump({'picks': {b[0]: [str(b[1]['val_key'][i]) for i in b[3]] for b in blocks}, 'gallery_ranks': picks},
              open(os.path.join(OUT, f'A1_picks{a.out_tag}.json'), 'w'), indent=1)
    save(fig, 'Fig_TokenCAM_Comparison'); plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- A5
def a5():
    from scipy.stats import gaussian_kde
    from sklearn.metrics import silhouette_score
    plt = mpl(); rows, dist = [], {}
    for s in a.settings.split(','):
        m, R = load(s); y = m['ulb_y']; C = len(m['names'])
        for r in [r for r in RUNS if r in R]:
            X = R[r]['ulb_feat'].astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
            S = np.zeros((C, X.shape[1]), np.float32); n = np.bincount(y, minlength=C).astype(np.float32)
            np.add.at(S, y, X)
            own = S[y] - X; nown = n[y] - 1                       # leave-one-out own centre
            mu = S / np.maximum(n, 1)[:, None]; mu /= np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8
            own /= np.linalg.norm(own, axis=1, keepdims=True) + 1e-8
            cs = X @ mu.T; cs[np.arange(len(y)), y] = -np.inf
            co = np.where(nown > 0, (X * own).sum(1), np.nan)
            margin = co - cs.max(1); intra = 1 - co
            G = mu @ mu.T; inter = 1 - G[np.triu_indices(C, 1)]
            Sx = X @ X.T; np.fill_diagonal(Sx, -np.inf); nn = np.argsort(-Sx, 1)[:, :10]
            knn = {k: float(np.mean([np.bincount(y[nn[i, :k]], minlength=C).argmax() == y[i] for i in range(len(y))]))
                   for k in (1, 5, 10)}
            sub = np.random.RandomState(0).choice(len(y), min(len(y), 5000), replace=False)
            sil = float(silhouette_score(X[sub], y[sub], metric='cosine'))
            ok = ~np.isnan(margin)
            rows.append(dict(setting=s, method=NAME[r], n=int(ok.sum()), mean_margin=float(np.nanmean(margin)),
                             neg_margin_pct=float(100 * np.mean(margin[ok] < 0)), intra_cos_dist=float(np.nanmean(intra)),
                             inter_cos_dist=float(inter.mean()), silhouette=sil, knn1=100 * knn[1], knn5=100 * knn[5],
                             knn10=100 * knn[10]))
            dist[(s, r)] = (margin[ok], intra[ok], inter)
            print(json.dumps(rows[-1]), flush=True)
    import csv
    with open(os.path.join(OUT, f'A5_feature_discriminability{a.out_tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(OUT, f'A5_distributions{a.out_tag}.npz'),
                        **{f'{s}__{r}__{k}': v for (s, r), t in dist.items() for k, v in zip(('margin', 'intra', 'inter'), t)})
    sets = list(dict.fromkeys(s for s, _ in dist))
    fig, axs = plt.subplots(2, len(sets), figsize=(1.45 * len(sets) + 0.6, 2.9), squeeze=False,
                            gridspec_kw={'height_ratios': [1.7, 1]})
    xs = np.linspace(-0.8, 0.9, 300)
    for j, s in enumerate(sets):
        rr = [r for r in RUNS if (s, r) in dist]; ax = axs[0, j]
        for k, r in enumerate(rr):     # ridgeline, CrossPrior on top
            v = dist[(s, r)][0]; d = gaussian_kde(v)(xs); d = d / d.max() * 0.9; b = (len(rr) - 1 - k)
            ax.fill_between(xs, b, b + d, color=COL[r], alpha=0.35, lw=0, zorder=2 + k)
            ax.plot(xs, b + d, color=COL[r], lw=1.0 if r == 'zs3auto_last' else 0.7, zorder=3 + k)
            md = float(np.median(v)); ax.plot([md, md], [b, b + 0.9 * gaussian_kde(v)(md)[0] / gaussian_kde(v)(xs).max()],
                                              color=COL[r], lw=0.8, zorder=3 + k)
            ax.text(0.93, b + 0.05, f'{md:+.2f}', ha='left', va='bottom', fontsize=5.3, color=INK, clip_on=False,
                    weight='bold' if r == 'zs3auto_last' else 'normal')
        ax.axvline(0, color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.set_yticks(range(len(rr))); ax.set_yticklabels([NAME[r] for r in rr][::-1] if j == 0 else [], fontsize=6)
        ax.set_ylim(-0.1, len(rr)); ax.set_xlim(-0.8, 0.9); ax.set_title(DNAME[s.split('_')[0]], pad=3)
        clean(ax, grid=None); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
        ax.set_xlabel('nearest-class margin' if j == len(sets) // 2 else '', fontsize=6)
        ax = axs[1, j]; vals = [next(o['knn1'] for o in rows if o['setting'] == s and o['method'] == NAME[r]) for r in rr]
        yy = np.arange(len(rr))[::-1]
        ax.barh(yy, vals, height=0.62, color=[COL[r] for r in rr], zorder=2)
        for q, (v, r) in enumerate(zip(vals, rr)):
            ax.text(v + 1, yy[q], f'{v:.1f}', va='center', fontsize=5.3, color=INK, weight='bold' if r == 'zs3auto_last' else 'normal')
        ax.set_xlim(0, 100); ax.set_yticks(yy); ax.set_yticklabels([NAME[r] for r in rr] if j == 0 else [], fontsize=6)
        ax.set_xlabel('1-NN accuracy (%)' if j == len(sets) // 2 else '', fontsize=6); clean(ax); ax.tick_params(axis='y', length=0)
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    save(fig, 'Fig_Feature_Discriminability'); plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- A8
PARTS = {'Head': ('forehead', 'crown', 'nape', 'left eye', 'right eye'), 'Beak': ('beak',), 'Wing': ('left wing', 'right wing'),
         'Breast': ('breast',), 'Belly': ('belly',), 'Tail': ('tail',)}


def a8():
    from PIL import Image
    plt = mpl()
    s = 'cub_200'; m, R = load(s); rr = [r for r in ('fm_last', 'svb_last', 'zs3bal_last', 'zs3dino_last', 'zs3auto_last') if r in R]
    root = os.path.dirname(find_img(m['val_paths'][0]))
    while not os.path.exists(os.path.join(root, 'images.txt')) and root != os.path.dirname(root):
        root = os.path.dirname(root)                                         # .../CUB_200_2011
    ids = {l.split()[1]: l.split()[0] for l in open(os.path.join(root, 'images.txt'))}
    box = {l.split()[0]: list(map(float, l.split()[1:])) for l in open(os.path.join(root, 'bounding_boxes.txt'))}
    pname = {l.split(' ', 1)[0]: l.split(' ', 1)[1].strip() for l in open(os.path.join(root, 'parts', 'parts.txt'))}
    parts = collections.defaultdict(dict)
    for l in open(os.path.join(root, 'parts', 'part_locs.txt')):
        i, p, x, yy, v = l.split()
        if v == '1':
            parts[i][pname[p]] = (float(x), float(yy))
    res = []
    for i, p in enumerate(m['val_paths']):
        k = '/'.join(key(p).split('/')[-2:]); iid = ids.get(k)
        if iid is None:
            continue
        W0, H0 = Image.open(find_img(p)).size; r_ = 256
        nw, nh = (r_, round(H0 * r_ / W0)) if W0 <= H0 else (round(W0 * r_ / H0), r_); sx, sy = nw / W0, nh / H0
        l, t = (nw - 224) // 2, (nh - 224) // 2
        bx, by, bw, bh = box[iid]; x0, y0 = bx * sx - l, by * sy - t; x1, y1 = (bx + bw) * sx - l, (by + bh) * sy - t
        yy, xx = np.mgrid[0:224, 0:224] + 0.5
        inb = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        pp = {g: [((px * sx - l), (py * sy - t)) for n in ns for (nn_, (px, py)) in parts[iid].items() if nn_ == n]
              for g, ns in PARTS.items()}
        rowd = {'i': i, 'box_frac': float(inb.mean())}
        for r in rr:
            up = norm01(np.asarray(Image.fromarray(R[r]['val_cam'][i].astype(np.float32)).resize((224, 224), Image.BILINEAR)))
            rowd[f'{r}_fg'] = float(up[inb].sum() / max(up.sum(), 1e-8))       # share of (min-max normalised) response in the box
            pk = np.unravel_index(np.argmax(up), up.shape); rowd[f'{r}_point'] = bool(inb[pk])
            for g, pts in pp.items():   # part response: normalised map at the annotated part (5x5 px mean), max over the group
                pts = [(int(px), int(py)) for px, py in pts if 0 <= px < 224 and 0 <= py < 224]
                if pts:
                    rowd[f'{r}_{g}'] = float(max(up[max(0, py - 2):py + 3, max(0, px - 2):px + 3].mean() for px, py in pts))
            rowd[f'{r}_ok'] = bool(R[r]['val_top5'][i, 0] == m['val_y'][i])
        res.append(rowd)
    import csv
    summ = []
    for subset in ('all', 'common_correct'):
        rows_ = res if subset == 'all' else [d for d in res if all(d[f'{r}_ok'] for r in rr)]
        for r in rr:
            o = dict(subset=subset, method=NAME[r], n=len(rows_), fg_energy=float(np.mean([d[f'{r}_fg'] for d in rows_])),
                     box_frac=float(np.mean([d['box_frac'] for d in rows_])),
                     pointing=100 * float(np.mean([d[f'{r}_point'] for d in rows_])))
            for g in PARTS:
                v = [d[f'{r}_{g}'] for d in rows_ if f'{r}_{g}' in d]
                o[f'resp_{g}'] = float(np.mean(v)) if v else float('nan'); o[f'n_{g}'] = len(v)
            summ.append(o); print(json.dumps(o), flush=True)
    with open(os.path.join(OUT, f'A8_part_localization{a.out_tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    json.dump(res, open(os.path.join(OUT, f'A8_per_image{a.out_tag}.json'), 'w'))
    al = [o for o in summ if o['subset'] == 'all']; yy = np.arange(len(rr))[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 1.75), gridspec_kw={'width_ratios': [1, 1, 1.6]})
    for ax, kk, lab, lim, fmt in ((axs[0], 'pointing', 'pointing game (%)', 100, '{:.1f}'),
                                  (axs[1], 'fg_energy', 'response inside box', 1, '{:.2f}')):
        v = [o[kk] for o in al]
        ax.barh(yy, v, height=0.62, color=[COL[r] for r in rr], zorder=2)
        for q, (x, r) in enumerate(zip(v, rr)):
            ax.text(x + lim * 0.015, yy[q], fmt.format(x), va='center', fontsize=5.5, color=INK,
                    weight='bold' if r == 'zs3auto_last' else 'normal')
        ax.set_xlim(0, lim * 1.12); ax.set_yticks(yy); ax.set_yticklabels([NAME[r] for r in rr] if ax is axs[0] else [], fontsize=6)
        ax.set_xlabel(lab, fontsize=6); clean(ax); ax.tick_params(axis='y', length=0)
    axs[1].axvline(np.mean([d['box_frac'] for d in res]), color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax = axs[2]; g = list(PARTS); gy = np.arange(len(g))[::-1]
    for q in range(len(g)):
        v = [o[f'resp_{g[q]}'] for o in al]; ax.plot([min(v), max(v)], [gy[q]] * 2, color=GRID, lw=2.2, zorder=1, solid_capstyle='round')
    for o, r in zip(al, rr):
        ax.scatter([o[f'resp_{x}'] for x in g], gy, s=16 if r == 'zs3auto_last' else 11, color=COL[r], zorder=3 if r == 'zs3auto_last' else 2,
                   edgecolor='white', linewidth=0.5, label=NAME[r])
    ax.set_yticks(gy); ax.set_yticklabels(g, fontsize=6); ax.set_xlabel('mean normalised response at part', fontsize=6)
    clean(ax); ax.tick_params(axis='y', length=0)
    ax.legend(fontsize=5.3, loc='lower left', bbox_to_anchor=(1.0, 0.0), handletextpad=0.2, borderaxespad=0)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'Fig_Part_Localization_Analysis'); plt.close(fig)


def combo():
    """Left half of each gallery (ranks 0..n-1) side by side: one big column per dataset; a method missing for a dataset
    is drawn as an empty tile."""
    from matplotlib.patches import Rectangle
    plt = mpl(); sets = a.settings.split(','); cw, gap, sg, lab, hd = 0.5, 0.025, 0.18, 0.22, 0.42
    rows = [int(x) for x in a.rows.split(',')] if a.rows else list(range(a.n_gallery)); n = len(rows)
    WRAP = {'FreeMatch': 'Free\nMatch', 'SemiVisBooster': 'SemiVis\nBooster', 'Fixed CLIP': 'Fixed\nCLIP',
            'Fixed DINOv2': 'Fixed\nDINOv2', 'CrossPrior': 'Cross\nPrior', 'Input': 'Input'}
    fs = a.fs or 4.6
    if a.fs:
        hd = 0.3 + 2.3 * fs / 72; lab = 0.05 if a.rows else lab
    nc = len(RUNS) + 1; bw = nc * (cw + gap) - gap
    W = lab + len(sets) * bw + (len(sets) - 1) * sg + 0.05; H = hd + n * (cw + gap)
    fig = plt.figure(figsize=(W, H)); used = {}
    for b, s in enumerate(sets):
        m, R, rr, order, _ = ranked(s); x0 = lab + b * (bw + sg); order = [order[k] for k in rows]
        used[s] = {k: str(m['val_key'][i]) for k, i in zip(rows, order)}
        fig.text((x0 + bw / 2) / W, (H - 0.1) / H, DNAME[s.split('_')[0]], ha='center', va='center', fontsize=7.5,
                 weight='bold', color=INK)
        for j, nm in enumerate(['Input'] + [NAME[r] for r in RUNS]):
            fig.text((x0 + j * (cw + gap) + cw / 2) / W, (H - 0.2 - (hd - 0.2) / 2) / H, WRAP[nm] if a.fs else nm,
                     ha='center', va='center', fontsize=fs, linespacing=1.0,
                     color=INK, weight='bold' if j and RUNS[j - 1] == 'zs3auto_last' else 'normal')
        for q, i in enumerate(order):
            img, _ = crop(m['val_paths'][i]); top = H - hd - q * (cw + gap)
            if b == 0 and not a.rows:
                fig.text((lab - 0.04) / W, (top - cw / 2) / H, f'#{q}', ha='right', va='center', fontsize=5.5)
            for j in range(nc):
                ax = fig.add_axes([(x0 + j * (cw + gap)) / W, (top - cw) / H, cw / W, cw / H]); ax.set_axis_off()
                k = RUNS[j - 1] if j else None
                if j and k not in R:
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color='#f2f2f2'))
                    ax.text(0.5, 0.5, 'n/a', transform=ax.transAxes, ha='center', va='center', fontsize=5, color=INK2); continue
                ax.imshow(img)
                if j:
                    ax.imshow(norm01(R[k]['val_cam'][i]), cmap='jet', alpha=0.5, extent=(-0.5, 223.5, 223.5, -0.5),
                              interpolation='bicubic', vmin=0, vmax=1)
                    good = int(R[k]['val_top5'][i, 0]) == int(m['val_y'][i])
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, clip_on=False,
                                           lw=1.3 if k == 'zs3auto_last' else 0.8, edgecolor=OK if good else BAD))
    json.dump(used, open(os.path.join(OUT, f'combo_tokencam{a.out_tag}.json'), 'w'), indent=1)
    o = os.path.join(OUT, 'figs', f'Fig_TokenCAM_Combo{a.out_tag}')
    fig.savefig(o + '.png', dpi=300); fig.savefig(o + '.pdf'); plt.close(fig); print('combo', o, flush=True)


{'dump': dump, 'gallery': gallery, 'combo': combo, 'a1': a1, 'a5': a5, 'a8': a8}[a.mode]()
