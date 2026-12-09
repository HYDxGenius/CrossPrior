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
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['dump', 'a1', 'a5', 'a8'])
ap.add_argument('--settings', default='cub_200')
ap.add_argument('--runs', default='fm_last,svb_last,zs3bal_last,zs3dino_last,zs3auto_last')
ap.add_argument('--ckpt_roots', default=os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench'))
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
ap.add_argument('--device', default='cuda')
ap.add_argument('--max_ulb', type=int, default=8000)
ap.add_argument('--per_set', type=int, default=4)
ap.add_argument('--out_tag', default='')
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
        p = os.path.join(root, f'{r}_{s}_s0', 'model_best.pth')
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
            cp = os.path.join(REPO, 'configs', f'{r}_{s}_s0.yaml')
            rc = yaml.safe_load(open(cp if os.path.exists(cp) else os.path.join(REPO, 'configs_site', f'{r}_{s}_s0.yaml')))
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
    for root, _, files in os.walk(a.data):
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


# ------------------------------------------------------------------------------------------------------------- A1
def a1():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.size': 6.5, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
    pool, picked = {}, []
    for s in a.settings.split(','):
        m, R = load(s)
        rr = [r for r in RUNS if r in R]
        y = m['val_y']; ok = {r: R[r]['val_top5'][:, 0] == y for r in rr}
        base = [r for r in ('fm_last', 'svb_last') if r in rr]
        cats = collections.OrderedDict()
        cats['all_correct'] = np.where(np.all([ok[r] for r in rr], 0))[0]
        cats['crossprior_corrects_baselines'] = np.where(ok['zs3auto_last'] & np.all([~ok[r] for r in base], 0))[0]
        cats['crossprior_only'] = np.where(ok['zs3auto_last'] & np.all([~ok[r] for r in rr if r != 'zs3auto_last'], 0))[0]
        cats['all_wrong'] = np.where(np.all([~ok[r] for r in rr], 0))[0]
        pool[s] = {c: [str(m['val_key'][i]) for i in v] for c, v in cats.items()}
        rs = np.random.RandomState(0); take = []
        order = ['all_correct', 'crossprior_corrects_baselines', 'crossprior_only', 'crossprior_corrects_baselines']
        for c in order[:a.per_set]:
            v = [i for i in cats[c] if i not in take] or [i for i in cats['crossprior_corrects_baselines'] if i not in take]
            if v:
                take.append(int(rs.choice(v)))
        picked.append((s, m, R, rr, take))
    json.dump({'rule': 'per setting, RandomState(0) draws from: all correct, CrossPrior right & both SSL baselines wrong, '
                       'CrossPrior the only right model, CrossPrior right & both SSL baselines wrong (no hand picking)',
               'pool_sizes': {s: {c: len(v) for c, v in p.items()} for s, p in pool.items()}, 'pool': pool,
               'picked': {s: [str(m['val_key'][i]) for i in t] for s, m, _, _, t in picked}},
              open(os.path.join(OUT, 'A1_tokencam_pool.json'), 'w'), indent=1)
    rr = picked[0][3]; nc = 1 + len(rr); nr = sum(len(t) for *_, t in picked)
    W = 6.9; lab = 0.16; cw = (W - lab) / nc; txt = 0.13; rh = cw + txt; H = 0.14 + rh * nr
    fig = plt.figure(figsize=(W, H))
    for j, n in enumerate(['Input'] + [NAME[r] for r in rr]):
        fig.text((lab + cw * (j + 0.5)) / W, 1 - 0.07 / H, n, ha='center', va='center', fontsize=7)
    r0 = 0
    for s, m, R, rr, take in picked:
        fig.text(0.4 * lab / W, 1 - (0.14 + rh * (r0 + len(take) / 2)) / H, DNAME[s.split('_')[0]], rotation=90,
                 ha='center', va='center', fontsize=7)
        for ri, i in enumerate(take):
            img, _ = crop(m['val_paths'][i]); top = 1 - (0.14 + rh * (r0 + ri)) / H
            for j in range(nc):
                ax = fig.add_axes([(lab + cw * j) / W, top - cw / H, cw / W * 0.98, cw / H * 0.98])
                ax.imshow(img); ax.set_axis_off()
                if j == 0:
                    fig.text((lab + cw * (j + 0.5)) / W, top - (cw + txt * 0.45) / H, short(m['names'][m['val_y'][i]]),
                             ha='center', va='center', fontsize=5.2, style='italic')
                    continue
                r = rr[j - 1]; cam = R[r]['val_cam'][i].astype(np.float32)
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                ax.imshow(cam, cmap='inferno', alpha=0.55, extent=(-0.5, 223.5, 223.5, -0.5), interpolation='bilinear',
                          vmin=0, vmax=1)
                pc, pp = int(R[r]['val_top5'][i, 0]), float(R[r]['val_top5p'][i, 0]); good = pc == int(m['val_y'][i])
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=1.0, clip_on=False,
                                       edgecolor=OK if good else BAD))
                fig.text((lab + cw * (j + 0.5)) / W, top - (cw + txt * 0.45) / H, f'{short(m["names"][pc], 14)} ({pp:.2f})',
                         ha='center', va='center', fontsize=5.2, color=OK if good else BAD)
        r0 += len(take)
    save(fig, 'Fig_TokenCAM_Comparison'); plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- A5
def a5():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import silhouette_score
    plt.rcParams.update({'font.size': 6.5, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
    rows, dist = [], {}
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
    with open(os.path.join(OUT, 'A5_feature_discriminability.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(OUT, 'A5_distributions.npz'),
                        **{f'{s}__{r}__{k}': v for (s, r), t in dist.items() for k, v in zip(('margin', 'intra', 'inter'), t)})
    sets = list(dict.fromkeys(s for s, _ in dist)); cols = plt.get_cmap('tab10').colors
    fig, axs = plt.subplots(2, len(sets), figsize=(6.9, 2.9), squeeze=False)
    for j, s in enumerate(sets):
        rr = [r for r in RUNS if (s, r) in dist]
        ax = axs[0, j]
        vp = ax.violinplot([dist[(s, r)][0] for r in rr], showmedians=True, showextrema=False, widths=0.8)
        for k, b in enumerate(vp['bodies']):
            b.set_facecolor(cols[k]); b.set_edgecolor('none'); b.set_alpha(0.75)
        vp['cmedians'].set_color('k'); vp['cmedians'].set_linewidth(0.6)
        ax.axhline(0, color='0.5', lw=0.5, ls='--'); ax.set_xticks([]); ax.set_title(DNAME[s.split('_')[0]], fontsize=7, pad=2)
        if j == 0:
            ax.set_ylabel('nearest-class margin')
        ax = axs[1, j]
        for k, r in enumerate(rr):
            ax.hist(dist[(s, r)][1], bins=40, range=(0, 1.2), histtype='step', color=cols[k], lw=0.8, density=True)
            ax.hist(dist[(s, r)][2], bins=40, range=(0, 1.2), histtype='step', color=cols[k], lw=0.8, ls=':', density=True)
        ax.set_xlim(0, 1.2); ax.set_yticks([])
        ax.set_xlabel('cosine distance (solid: intra, dotted: inter)', fontsize=5.5)
        for ax in axs[:, j]:
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=5.5, length=2, width=0.5)
    rr = [r for r in RUNS if any((s, r) in dist for s in sets)]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=cols[k]) for k in range(len(rr))], [NAME[r] for r in rr],
               loc='lower center', ncol=len(rr), frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.6, w_pad=0.4)
    save(fig, 'Fig_Feature_Discriminability'); plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- A8
PARTS = {'Head': ('forehead', 'crown', 'nape', 'left eye', 'right eye'), 'Beak': ('beak',), 'Wing': ('left wing', 'right wing'),
         'Breast': ('breast',), 'Tail': ('tail',)}


def a8():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.size': 6.5, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
    s = 'cub_200'; m, R = load(s); rr = [r for r in ('fm_last', 'svb_last', 'zs3auto_last') if r in R]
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
        W0, H0 = Image.open(find_img(p)).size; r_ = 256; sx = sy = r_ / min(W0, H0)
        nw, nh = (r_, round(H0 * r_ / W0)) if W0 <= H0 else (round(W0 * r_ / H0), r_); sx, sy = nw / W0, nh / H0
        l, t = (nw - 224) // 2, (nh - 224) // 2
        bx, by, bw, bh = box[iid]; x0, y0 = bx * sx - l, by * sy - t; x1, y1 = (bx + bw) * sx - l, (by + bh) * sy - t
        yy, xx = np.mgrid[0:224, 0:224] + 0.5
        inb = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        pp = {g: [((px * sx - l), (py * sy - t)) for n in ns for (nn_, (px, py)) in parts[iid].items() if nn_ == n]
              for g, ns in PARTS.items()}
        rowd = {'i': i}
        for r in rr:
            c = R[r]['val_cam'][i].astype(np.float32)
            up = np.asarray(Image.fromarray(c).resize((224, 224), Image.BILINEAR))
            e = np.clip(up, 0, None)
            rowd[f'{r}_fg'] = float(e[inb].sum() / max(e.sum(), 1e-8))
            pk = np.unravel_index(np.argmax(up), up.shape); rowd[f'{r}_point'] = bool(inb[pk])
            u = (up - up.min()) / (up.max() - up.min() + 1e-8); hi = u >= 0.5
            for g, pts in pp.items():
                pts = [(px, py) for px, py in pts if 0 <= px < 224 and 0 <= py < 224]
                if pts:   # part hit: the high-response region (>= 0.5 of the per-image range) within 16 px of the part
                    rowd[f'{r}_{g}'] = bool(any(hi[max(0, int(py) - 16):int(py) + 17, max(0, int(px) - 16):int(px) + 17].any()
                                                for px, py in pts))
            rowd[f'{r}_ok'] = bool(R[r]['val_top5'][i, 0] == m['val_y'][i])
        res.append(rowd)
    import csv
    summ = []
    for subset in ('all', 'common_correct'):
        rows_ = res if subset == 'all' else [d for d in res if all(d[f'{r}_ok'] for r in rr)]
        for r in rr:
            o = dict(subset=subset, method=NAME[r], n=len(rows_), fg_energy=float(np.mean([d[f'{r}_fg'] for d in rows_])),
                     pointing=100 * float(np.mean([d[f'{r}_point'] for d in rows_])))
            for g in PARTS:
                v = [d[f'{r}_{g}'] for d in rows_ if f'{r}_{g}' in d]
                o[f'hit_{g}'] = 100 * float(np.mean(v)) if v else float('nan'); o[f'n_{g}'] = len(v)
            summ.append(o); print(json.dumps(o), flush=True)
    with open(os.path.join(OUT, 'A8_part_localization.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    json.dump(res, open(os.path.join(OUT, 'A8_per_image.json'), 'w'))
    cols = plt.get_cmap('tab10').colors
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 1.9), gridspec_kw={'width_ratios': [1, 2.2]})
    ax = axs[0]
    vp = ax.violinplot([[d[f'{r}_fg'] for d in res] for r in rr], showmedians=True, showextrema=False, widths=0.8)
    for k, b in enumerate(vp['bodies']):
        b.set_facecolor(cols[k]); b.set_edgecolor('none'); b.set_alpha(0.75)
    vp['cmedians'].set_color('k'); vp['cmedians'].set_linewidth(0.6)
    ax.set_xticks([]); ax.set_ylabel('foreground energy ratio')
    ax = axs[1]; al = [o for o in summ if o['subset'] == 'all']; g = list(PARTS); wd = 0.8 / len(rr)
    for k, o in enumerate(al):
        ax.bar(np.arange(len(g)) + (k - (len(rr) - 1) / 2) * wd, [o[f'hit_{x}'] for x in g], wd, color=cols[k], label=o['method'])
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g); ax.set_ylabel('part hit rate (%)'); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=6, ncol=len(rr), loc='upper center', bbox_to_anchor=(0.5, 1.18))
    for ax in axs:
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=6, length=2, width=0.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'Fig_Part_Localization_Analysis'); plt.close(fig)


{'dump': dump, 'a1': a1, 'a5': a5, 'a8': a8}[a.mode]()
