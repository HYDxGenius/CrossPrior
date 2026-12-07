"""ICME qualitative + t-SNE figures from the real checkpoints (FreeMatch / SemiVisBooster / WitnessMatch, 1 label/class).

  infer   (GPU) for each setting: official TEST split (built exactly as train.py's sealed path: eval_split=test,
          seed 10000+0), EMA weights of each run's model_best.pth, saves predictions + pre-head features to
          outputs/fig_icme/<setting>.npz. No test accuracy is computed, printed or saved; only per-image predictions
          are kept, for the figures.
  select  (CPU) deterministic, no hand picking:
          qualitative: per setting two test images, drawn with RandomState(0) from
            A = {WitnessMatch right, FreeMatch wrong, SemiVisBooster wrong}
            B = {WitnessMatch right, exactly one baseline right}  (falls back to A if B is empty)
          the "representative image" of a predicted class = that class's labelled image of the seed-0 run split.
          t-SNE: 10 classes drawn with RandomState(0) (same classes for the three models), all their test images,
            L2-normalised features, TSNE(perplexity=30, init='pca', learning_rate='auto', random_state=0) per model,
            no outlier removal. Writes outputs/fig_icme/<setting>_qual.json and <setting>_tsne.tsv (small, text).
  compose (CPU) builds fig_icme_qual.pdf (6x4) and fig_icme_tsne.pdf (2x3) from the json/tsv files of all settings
          (image paths are dataset-relative, resolved under --data).
usage: python tools/fig_icme.py infer  --settings cub_200 --ckpt_root code/saved_models/cub_ssl_bench
       python tools/fig_icme.py select --settings cub_200
       python tools/fig_icme.py compose
"""
import argparse, json, os, sys, types
import numpy as np, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'outputs', 'fig_icme')
RUNS = [('fm_last', 'FreeMatch'), ('svb_last', 'SemiVisBooster'), ('zs3bal_last', 'WitnessMatch')]
DNAME = {'cub': 'CUB-200-2011', 'cars': 'Stanford Cars', 'aircraft': 'FGVC-Aircraft'}
ROOTS = ('CUB_200_2011/', 'stanford_cars/', 'fgvc-aircraft-2013b/')
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['infer', 'select', 'compose'])
ap.add_argument('--settings', default='cub_200,cars_196,aircraft_100')
ap.add_argument('--ckpt_root', default=os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench'))
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)


def rel(p):
    p = os.path.abspath(p)
    for r in ROOTS:
        if r in p:
            return r + p.split(r, 1)[1]
    raise ValueError(p)


def cfg(s):
    d = yaml.safe_load(open(os.path.join(REPO, 'configs', f'zs3bal_last_{s}_s0.yaml')).read()
                       .replace('__DATA__', a.data).replace('__WEIGHTS__', a.weights).replace('__NW__', '4'))
    d.setdefault('ulb_num_labels', None); d.setdefault('lb_imb_ratio', 1); d.setdefault('ulb_imb_ratio', 1)
    return d


def build(d, split):
    from semilearn.core.utils import get_dataset
    d = dict(d); d['eval_split'] = split
    if split == 'test':
        d['seed'] = 10000 + int(d['seed'])          # exactly train.py's sealed path
    args = types.SimpleNamespace(**d)
    np.random.seed(args.seed)
    return get_dataset(args, 'freematch', args.dataset, args.num_labels, args.num_classes, percentage=-1,
                       data_dir=args.data_dir, include_lb_to_ulb=True)


def infer():
    import torch
    sys.path.insert(0, os.path.join(REPO, 'code')); os.chdir(os.path.join(REPO, 'code'))
    from semilearn.core.utils import get_data_loader
    from semilearn.nets import clip_vit_base_patch16_224_last
    for s in a.settings.split(','):
        d = cfg(s)
        te = build(d, 'test')['eval']; lb = build(d, 'val')['train_lb']
        dl = get_data_loader(types.SimpleNamespace(**d), te, 128, data_sampler=None, num_workers=4, drop_last=False)
        res = {'paths': np.array([rel(p) for p in te.data]), 'y': np.asarray(te.targets),
               'lb_paths': np.array([rel(p) for p in lb.data]), 'lb_y': np.asarray(lb.targets)}
        for r, _ in RUNS:
            ck = torch.load(os.path.join(a.ckpt_root, f'{r}_{s}_s0', 'model_best.pth'), map_location='cpu',
                            weights_only=False)['ema_model']
            ck = {k[7:] if k.startswith('module.') else k: v for k, v in ck.items()}
            net = clip_vit_base_patch16_224_last(num_classes=int(d['num_classes']))
            net.load_state_dict(ck, strict=True)
            net = net.cuda().eval(); P, F_ = [], []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                for b in dl:
                    o = net(b['x_lb'].cuda())
                    P.append(o['logits'].argmax(1).cpu()); F_.append(o['feat'].float().cpu())
            res[f'pred_{r}'] = torch.cat(P).numpy(); res[f'feat_{r}'] = torch.cat(F_).numpy().astype(np.float16)
            del net; torch.cuda.empty_cache()
        np.savez_compressed(os.path.join(OUT, f'{s}.npz'), **res)
        print(f'infer {s}: {len(te.data)} test images, {len(RUNS)} runs -> outputs/fig_icme/{s}.npz', flush=True)


def select():
    from sklearn.manifold import TSNE
    for s in a.settings.split(','):
        z = np.load(os.path.join(OUT, f'{s}.npz'), allow_pickle=False)
        y = z['y']; ok = {r: z[f'pred_{r}'] == y for r, _ in RUNS}
        A = np.where(ok['zs3bal_last'] & ~ok['fm_last'] & ~ok['svb_last'])[0]
        B = np.where(ok['zs3bal_last'] & (ok['fm_last'] ^ ok['svb_last']))[0]
        rs = np.random.RandomState(0)
        i1 = int(rs.choice(A)); i2 = int(rs.choice(B if len(B) else np.setdiff1d(A, [i1])))
        rep = {}
        for p, c in zip(z['lb_paths'], z['lb_y']):
            rep.setdefault(int(c), str(p))
        rows = [{'img': str(z['paths'][i]), 'y': int(y[i]),
                 'pred': {r: int(z[f'pred_{r}'][i]) for r, _ in RUNS},
                 'rep': {r: rep[int(z[f'pred_{r}'][i])] for r, _ in RUNS}} for i in (i1, i2)]
        json.dump({'setting': s, 'rule': 'A then B, RandomState(0)', 'nA': int(len(A)), 'nB': int(len(B)), 'rows': rows},
                  open(os.path.join(OUT, f'{s}_qual.json'), 'w'), indent=1)
        C = int(y.max()) + 1
        cls = np.sort(np.random.RandomState(0).choice(C, 10, replace=False))
        m = np.isin(y, cls)
        with open(os.path.join(OUT, f'{s}_tsne.tsv'), 'w') as f:
            f.write('run\tlabel\tx\ty\n')
            for r, _ in RUNS:
                X = z[f'feat_{r}'][m].astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
                E = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=0).fit_transform(X)
                for lab, (u, v) in zip(y[m], E):
                    f.write(f'{r}\t{int(lab)}\t{u:.3f}\t{v:.3f}\n')
        print(f'select {s}: nA={len(A)} nB={len(B)}, t-SNE classes {cls.tolist()} ({int(m.sum())} images)', flush=True)


def compose():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    plt.rcParams.update({'font.family': 'serif', 'font.size': 6.5, 'pdf.fonttype': 42})
    sets = [s for s in a.settings.split(',') if os.path.exists(os.path.join(OUT, f'{s}_qual.json'))]

    def find(p):
        for base in (a.data, os.path.join(a.data, '..')):
            q = os.path.join(base, p)
            if os.path.exists(q):
                return q
        hits = [os.path.join(r, p) for r, _, _ in os.walk(a.data) if os.path.exists(os.path.join(r, p))]
        if not hits:
            raise FileNotFoundError(p)
        return hits[0]

    def square(p, n=256):
        im = Image.open(find(p)).convert('RGB'); w, h = im.size; k = min(w, h)
        return im.crop(((w - k) // 2, (h - k) // 2, (w - k) // 2 + k, (h - k) // 2 + k)).resize((n, n), Image.BICUBIC)

    # qualitative 6 x 4, single column (3.3 in), no gaps
    W = 3.3; lab = 0.16; cw = (W - lab) / 4
    fig = plt.figure(figsize=(W, cw * 6 + 0.13))
    for j, (_, name) in enumerate([('', 'Input')] + RUNS):
        fig.text((lab + cw * (j + 0.5)) / W, 1 - 0.065 / (cw * 6 + 0.13), name, ha='center', va='center')
    H = cw * 6 + 0.13
    for gi, s in enumerate(sets):
        q = json.load(open(os.path.join(OUT, f'{s}_qual.json')))
        fig.text(0.5 * lab / W, 1 - (0.13 + cw * (2 * gi + 1)) / H, DNAME[s.split('_')[0]], rotation=90,
                 ha='center', va='center')
        for ri, row in enumerate(q['rows']):
            r = 2 * gi + ri
            cells = [(row['img'], None)] + [(row['rep'][k], row['pred'][k] == row['y']) for k, _ in RUNS]
            for j, (p, right) in enumerate(cells):
                ax = fig.add_axes([(lab + cw * j) / W, 1 - (0.13 + cw * (r + 1)) / H, cw / W, cw / H])
                ax.imshow(square(p)); ax.set_axis_off()
                if right is not None:
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=1.6, clip_on=False,
                                           edgecolor='#2e8b57' if right else '#c0392b'))
    fig.savefig(os.path.join(OUT, 'fig_icme_qual.pdf'), dpi=300); fig.savefig(os.path.join(OUT, 'fig_icme_qual.png'), dpi=300)
    plt.close(fig)

    # t-SNE 2 x 3 (CUB, Cars), muted palette shared across models
    pal = ['#7f9bb3', '#c99b7a', '#8fb39a', '#b88f9e', '#b5b07a', '#8e8fb5', '#a7896f', '#79a9a6', '#b39a8f', '#9a9a9a']
    tsets = [s for s in a.settings.split(',') if os.path.exists(os.path.join(OUT, f'{s}_tsne.tsv'))
             and not s.startswith('aircraft')]
    W = 3.3; lab = 0.16; cw = (W - lab) / 3; H = cw * len(tsets) + 0.13
    fig = plt.figure(figsize=(W, H))
    for j, (_, name) in enumerate(RUNS):
        fig.text((lab + cw * (j + 0.5)) / W, 1 - 0.065 / H, name, ha='center', va='center')
    for gi, s in enumerate(tsets):
        t = [l.rstrip('\n').split('\t') for l in open(os.path.join(OUT, f'{s}_tsne.tsv'))][1:]
        labs = sorted({int(x[1]) for x in t}); col = {c: pal[i % len(pal)] for i, c in enumerate(labs)}
        fig.text(0.5 * lab / W, 1 - (0.13 + cw * (gi + 0.5)) / H, DNAME[s.split('_')[0]], rotation=90, ha='center', va='center')
        for j, (r, _) in enumerate(RUNS):
            ax = fig.add_axes([(lab + cw * j) / W, 1 - (0.13 + cw * (gi + 1)) / H, cw / W, cw / H])
            pts = [x for x in t if x[0] == r]
            ax.scatter([float(x[2]) for x in pts], [float(x[3]) for x in pts], s=2.2, linewidths=0,
                       c=[col[int(x[1])] for x in pts])
            ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
            ax.margins(0.04)
    fig.savefig(os.path.join(OUT, 'fig_icme_tsne.pdf'), dpi=300); fig.savefig(os.path.join(OUT, 'fig_icme_tsne.png'), dpi=300)
    plt.close(fig)
    print('compose: outputs/fig_icme/fig_icme_qual.{pdf,png}, fig_icme_tsne.{pdf,png}', flush=True)


{'infer': infer, 'select': select, 'compose': compose}[a.mode]()
