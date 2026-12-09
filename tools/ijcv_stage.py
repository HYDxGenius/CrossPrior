"""IJCV stage-wise teacher/student figures from the state dumps of the Q9 re-runs (configs vis_dump_<setting>_s0, zs_dump_at
0,2048,4096,8192,20480; same configuration as adaptive CrossPrior seed 0, training unchanged by the dumps).

Every dump holds the ACTUAL teacher of that iteration (zs_p, after balancing), its prototypes (CLIP-space W; DINOv2-space
Wd, temperature t and target kappa when the teacher space is DINOv2), the training-time fused pseudo-label memory and the
EMA student. Nothing is rebuilt from final weights.

  prep  (GPU) per setting: student probabilities on the unlabelled pool (evaluation crop) for every dumped stage; frozen
        DINOv2-B embeddings when the run's teacher space is CLIP (only for the alternative-space comparison of A4 / A2);
        A2 gradient maps (LayerCAM, target = true class) of the CLIP-prototype score, the DINOv2-prototype score and the
        student logit on 5 pool images drawn with RandomState(0). Writes outputs/ijcv_stage/<setting>__prep.npz.
  figs  (CPU) A2, A3, A4, A6, A7, A9 figures + csv/json under outputs/ijcv_stage/ (pool true labels: diagnostics only).
"""
import argparse, collections, csv, json, math, os, sys, types
import numpy as np, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'outputs', 'ijcv_stage')
STAGES = [0, 2048, 4096, 8192, 20480]
DNAME = {'cub_200': 'CUB 1-shot', 'cub_400': 'CUB 2-shot', 'cars_196': 'Cars 1-shot', 'aircraft_100': 'Aircraft 1-shot',
         'semiaves_3959': 'Semi-Aves'}
OK, BAD = '#2ca02c', '#d62728'
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['prep', 'figs'])
ap.add_argument('--settings', default='cub_200')
ap.add_argument('--dump_root', default=os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench'))
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
ap.add_argument('--figs', default='a2,a3,a4,a6,a7,a9')
ap.add_argument('--out_tag', default='')
a = ap.parse_args()
os.makedirs(os.path.join(OUT, 'figs'), exist_ok=True)


def cfg(s):
    d = yaml.safe_load(open(os.path.join(REPO, 'configs', f'vis_dump_{s}_s0.yaml')).read()
                       .replace('__DATA__', a.data).replace('__WEIGHTS__', a.weights).replace('__NW__', '4'))
    d.setdefault('ulb_num_labels', None); d.setdefault('lb_imb_ratio', 1); d.setdefault('ulb_imb_ratio', 1)
    return d


def state(s, it):
    import torch
    return torch.load(os.path.join(a.dump_root, f'vis_dump_{s}_s0', 'dumps', f'state_{it}.pt'), map_location='cpu',
                      weights_only=False)


def keep_mask(pl, conf, c):
    sel = np.where(pl == c)[0]
    return sel[conf[sel] >= np.median(conf[sel])] if len(sel) else sel


def protos(E, lbE, lby, pl, conf, C, text=None):
    """Prototype rule of the growth step: norm(norm(mean labelled or text) + norm(mean kept unlabelled))."""
    W = np.zeros((C, E.shape[1]), np.float32)
    for c in range(C):
        v = np.zeros(E.shape[1], np.float32)
        if text is not None:
            v += text[c] / (np.linalg.norm(text[c]) + 1e-8)
        elif (lby == c).any():
            m = lbE[lby == c].mean(0); v += m / (np.linalg.norm(m) + 1e-8)
        k = keep_mask(pl, conf, c)
        if len(k):
            m = E[k].mean(0); v += m / (np.linalg.norm(m) + 1e-8)
        W[c] = v / (np.linalg.norm(v) + 1e-8)
    return W


# ------------------------------------------------------------------------------------------------------------ prep
def prep():
    import torch, torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    sys.path.insert(0, os.path.join(REPO, 'code')); os.chdir(os.path.join(REPO, 'code'))
    from semilearn.core.utils import get_dataset, get_data_loader
    from semilearn.nets import clip_vit_base_patch16_224_last
    from semilearn.algorithms.freematch.zs_match3 import dino_embeddings, CLIP_MEAN, CLIP_STD, FGSSL_WEIGHTS
    from semilearn.datasets.cv_datasets.fgvc_generic import NORM
    for s in a.settings.split(','):
        d = cfg(s); args = types.SimpleNamespace(**d); np.random.seed(args.seed)
        ds = get_dataset(args, 'freematch', args.dataset, args.num_labels, args.num_classes, percentage=-1,
                         data_dir=args.data_dir, include_lb_to_ulb=True)
        s0 = state(s, STAGES[0]); up = list(s0['ulb_paths']); uy = s0['ulb_y'].numpy()
        ev = ds['eval']; ev.data, ev.targets = np.array(up), uy
        dl = get_data_loader(args, ev, 128, data_sampler=None, num_workers=4, drop_last=False)
        kw = {'vt_proj': d['vt_proj'], 'text_embed_dim': int(d.get('text_embed_dim', 512))} if d.get('vt_proj') else {}
        out = {}
        for it in STAGES:
            st = state(s, it)
            net = clip_vit_base_patch16_224_last(num_classes=int(d['num_classes']), **kw)
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st['ema'].items()}, strict=True)
            net = net.cuda().eval(); P = []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                for b in dl:
                    P.append(net(b['x_lb'].cuda())['logits'].float().softmax(-1).cpu())
            out[f'ps_{it}'] = torch.cat(P).numpy().astype(np.float16)
            print(f'prep {s} @{it}: student acc(diag) {(out[f"ps_{it}"].argmax(1) == uy).mean():.4f} '
                  f'teacher acc(diag) {(st["zs_p"].float().argmax(1).numpy() == uy).mean():.4f}', flush=True)
            if it == STAGES[-1]:
                final_net = net
            else:
                del net
        if s0['space'] == 'clip':     # alternative-space embeddings, offline comparison only
            out['demb_alt'] = dino_embeddings(up, name='dinov2_b').numpy().astype(np.float16)
            out['lb_demb_alt'] = dino_embeddings(list(s0['lb_paths']), name='dinov2_b').numpy().astype(np.float16)
        # ---- A2: LayerCAM of the three scorers on 5 pool images (RandomState(0)), target = true class
        sf = state(s, STAGES[-1]); C = int(d['num_classes'])
        W = sf['W'].float().numpy() if sf['W'] is not None else None
        if s0['space'] == 'dino':
            Wd = sf['Wd'].float().numpy(); demb = s0['demb'].float().numpy(); ldemb = s0['lb_demb'].float().numpy()
        else:
            demb, ldemb = out['demb_alt'].astype(np.float32), out['lb_demb_alt'].astype(np.float32)
            Wd = protos(demb, ldemb, s0['lb_y'].numpy(), sf['pl_mem'].numpy(), sf['conf_mem'].float().numpy(), C)
        pick = np.random.RandomState(0).choice(len(up), 5, replace=False)
        import open_clip
        cm = open_clip.create_model('ViT-B-16', pretrained=None, force_quick_gelu=True)
        sd = torch.load(d['zs_weights'], map_location='cpu', weights_only=False)
        sd = sd['state_dict'] if isinstance(sd, dict) and 'state_dict' in sd else sd
        cm.load_state_dict({(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}, strict=True); cm = cm.cuda().eval()
        from semilearn.nets.dinov2_ext.dinov2 import DINOv2
        dm = DINOv2('base'); dm.load_state_dict(torch.load(os.path.join(FGSSL_WEIGHTS, 'dinov2_base.pth'), map_location='cpu'), strict=True)
        dm = dm.cuda().eval()
        blk = dm.blocks[-1]
        if isinstance(blk, torch.nn.ModuleList):
            blk = [m for m in blk if not isinstance(m, torch.nn.Identity)][-1]
        mean, std = NORM[d.get('norm_stats', 'imagenet')]
        tf = lambda mn, sd_: transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                                 transforms.Normalize(mn, sd_)])
        tfs, tfc, tfd = tf(mean, std), tf(CLIP_MEAN, CLIP_STD), tf((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

        def layercam(module, fwd, x, drop, batch_first=True):
            store = {}

            def hook(m, i, o):
                o.retain_grad(); store['t'] = o
            h = module.register_forward_hook(hook)
            score = fwd(x); score.backward(); h.remove()
            t, g = store['t'], store['t'].grad
            if not batch_first and t.shape[0] != 1:
                t, g = t.transpose(0, 1), g.transpose(0, 1)
            t, g = t[0, drop:].detach(), g[0, drop:]
            cam = torch.relu((torch.relu(g) * t).sum(1)); n = int(round(math.sqrt(cam.numel())))
            return cam.reshape(n, n).float().cpu().numpy()
        cams = {'clip': [], 'dino': [], 'student': []}
        for i in pick:
            im = Image.open(up[i]).convert('RGB'); c = int(uy[i])
            Wc = torch.tensor(W[c] if W is not None else s0['T'][c].numpy()).float().cuda()
            Wdc = torch.tensor(Wd[c]).float().cuda()
            x = tfc(im)[None].cuda().requires_grad_(False)
            cm.zero_grad()
            cams['clip'].append(layercam(cm.visual.transformer.resblocks[-1].ln_1,
                                         lambda z: F.normalize(cm.encode_image(z).float(), dim=-1)[0] @ Wc, x, 1,
                                         batch_first=getattr(cm.visual.transformer, 'batch_first', True)))
            dm.zero_grad(); x = tfd(im)[None].cuda()
            cams['dino'].append(layercam(blk.norm1, lambda z: F.normalize(dm.forward_features(z)['x_norm_clstoken'].float(), dim=-1)[0] @ Wdc,
                                         x, 1 + int(getattr(dm, 'num_register_tokens', 0))))
            final_net.zero_grad(); x = tfs(im)[None].cuda()
            cams['student'].append(layercam(final_net.blocks[-1].norm1, lambda z: final_net(z)['logits'][0, c].float(), x, 1))
        for k, v in cams.items():
            out[f'a2_{k}'] = np.stack(v).astype(np.float32)
        out['a2_idx'] = pick
        np.savez_compressed(os.path.join(OUT, f'{s}__prep.npz'), **out)
        print(f'prep {s}: done -> outputs/ijcv_stage/{s}__prep.npz', flush=True)


# ------------------------------------------------------------------------------------------------------------ figs
_IDX = None


def img(p):
    """Resolve a pool image path recorded on another machine by its last three components under --data."""
    global _IDX
    if os.path.exists(str(p)):
        return str(p)
    if _IDX is None:
        _IDX = {}
        for r, _, fs in os.walk(a.data):
            for f in fs:
                _IDX['/'.join(os.path.join(r, f).replace('\\', '/').split('/')[-3:])] = os.path.join(r, f)
    return _IDX['/'.join(str(p).replace('\\', '/').split('/')[-3:])]


def crop(p):
    from PIL import Image
    im = Image.open(img(p)).convert('RGB'); w, h = im.size; r = 256
    im = im.resize((r, round(h * r / w)) if w <= h else (round(w * r / h), r), Image.BILINEAR)
    w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)))


def short(n, k=20):
    n = str(n).replace('_', ' ')
    n = n.split('.', 1)[1] if n[:3].isdigit() and '.' in n[:5] else n
    return n if len(n) <= k else n[:k - 1] + '…'


def names(s):
    sys.path.insert(0, os.path.join(REPO, 'code'))
    from semilearn.datasets import class_names_for
    cn = class_names_for(types.SimpleNamespace(**cfg(s)))
    return [cn[k] for k in sorted(cn)]


def load(s):
    P = dict(np.load(os.path.join(OUT, f'{s}__prep.npz')))
    S = {it: state(s, it) for it in STAGES}
    s0 = S[STAGES[0]]
    D = dict(y=s0['ulb_y'].numpy(), paths=list(s0['ulb_paths']), space=s0['space'], C=s0['zs_p'].shape[1],
             emb=s0['emb'].float().numpy(), T=s0['T'].float().numpy(), lb_y=s0['lb_y'].numpy(),
             zp_raw=s0['zp_raw'].float().numpy(), kappa0=float(s0['kappa0']))
    if s0['space'] == 'dino':
        D['demb'], D['lb_demb'] = s0['demb'].float().numpy(), s0['lb_demb'].float().numpy()
    else:
        D['demb'], D['lb_demb'] = P['demb_alt'].astype(np.float32), P['lb_demb_alt'].astype(np.float32)
    for it in STAGES:
        st = S[it]; a_ = float(st['alpha'])
        ps = P[f'ps_{it}'].astype(np.float32); pt = st['zs_p'].float().numpy()
        lf = (1 - a_) * np.log(ps + 1e-8) + a_ * np.log(pt + 1e-8); pf = np.exp(lf - lf.max(1, keepdims=True)); pf /= pf.sum(1, keepdims=True)
        D[it] = dict(ps=ps, pt=pt, pf=pf, alpha=a_, pl=st['pl_mem'].numpy(), conf=st['conf_mem'].float().numpy(),
                     W=None if st['W'] is None else st['W'].float().numpy(), Wd=None if st['Wd'] is None else st['Wd'].float().numpy(),
                     t=st['t'], target=st['target'])
    D['P'] = P
    return D


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, length=2, width=0.5)


def save(fig, name):
    o = os.path.join(OUT, 'figs', name + a.out_tag)
    fig.savefig(o + '.pdf'); fig.savefig(o + '.png', dpi=600)
    print('fig', o + '.{pdf,png}', flush=True)


CASES = [('S✗ T✓ F✓', lambda s, t, f: ~s & t & f), ('S✓ T✗ F✓', lambda s, t, f: s & ~t & f),
         ('S✗ T✗ F✓', lambda s, t, f: ~s & ~t & f), ('S✗ T✗ F✗', lambda s, t, f: ~s & ~t & ~f)]


def a3(sets, Ds, plt):
    from matplotlib.patches import Rectangle
    rows, ex = [], {}
    for s in sets:
        D = Ds[s]; y = D['y']
        for it in STAGES[1:]:
            st = D[it]; ok = {k: st[k].argmax(1) == y for k in ('ps', 'pt', 'pf')}
            for name, f in CASES:
                m = f(ok['ps'], ok['pt'], ok['pf'])
                rows.append(dict(setting=s, iter=it, case=name, n=int(m.sum()), pct=100 * float(m.mean())))
        # examples: at the final stage, one image per case (RandomState(0)); its trajectory is shown over the stages
        st = D[STAGES[-1]]; ok = {k: st[k].argmax(1) == y for k in ('ps', 'pt', 'pf')}
        rs = np.random.RandomState(0); ex[s] = []
        early = (D[STAGES[1]]['pf'].argmax(1) != y)
        for name, f in CASES:
            m = f(ok['ps'], ok['pt'], ok['pf']); cand = np.where(m & early)[0] if (m & early).any() else np.where(m)[0]
            ex[s].append((name, int(rs.choice(cand)) if len(cand) else None, int(m.sum())))
    with open(os.path.join(OUT, 'A3_case_counts.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({s: [(n, None if i is None else str(Ds[s]['paths'][i]), c) for n, i, c in v] for s, v in ex.items()},
              open(os.path.join(OUT, 'A3_examples.json'), 'w'), indent=1)
    for s in sets:
        D = Ds[s]; nm = names(s); st_ = STAGES[1:]; cases = [e for e in ex[s] if e[1] is not None]
        W_ = 6.9; iw = 0.85; cw = (W_ - iw - 0.35) / len(st_); rh = 0.88; H = 0.2 + rh * len(cases)
        fig = plt.figure(figsize=(W_, H))
        for j, it in enumerate(st_):
            fig.text((0.35 + iw + cw * (j + 0.5)) / W_, 1 - 0.1 / H, f'iteration {it}', ha='center', fontsize=7)
        for r, (cname, i, cnt) in enumerate(cases):
            top = 1 - (0.2 + rh * r) / H; y = int(D['y'][i])
            fig.text(0.17 / W_, top - rh / 2 / H, f'{cname}\n(n={cnt})', rotation=90, ha='center', va='center', fontsize=6)
            ax = fig.add_axes([0.35 / W_, top - (rh - 0.06) / H, iw * 0.95 / W_, (rh - 0.08) / H])
            ax.imshow(crop(D['paths'][i])); ax.set_axis_off()
            ax.set_title(short(nm[y], 22), fontsize=5.3, pad=1.5, style='italic')
            for j, it in enumerate(st_):
                stt = D[it]; x0 = (0.35 + iw + cw * j + 0.06) / W_
                for k, (lab, key) in enumerate((('S', 'ps'), ('T', 'pt'), ('F', 'pf'))):
                    p = stt[key][i]; t3 = np.argsort(-p)[:3]
                    s_ = '  '.join(f'{short(nm[c], 13)} {p[c]:.2f}' for c in t3)
                    fig.text(x0, top - (0.16 + 0.22 * k) / H, f'{lab}: {s_}', fontsize=4.6, va='top',
                             color=OK if t3[0] == y else BAD, family='DejaVu Sans')
        save(fig, f'Fig_Teacher_Correction_Cases_{s}'); plt.close(fig)


def a4(sets, Ds, plt):
    from matplotlib.patches import Rectangle
    rows = []
    for s in sets:
        D = Ds[s]; y = D['y']; C = D['C']
        for it in STAGES:
            st = D[it]
            for sp in ('clip', 'dino'):
                if it == 0:
                    if sp == 'dino':
                        continue
                    E, Wm = D['emb'], D['T'] / np.linalg.norm(D['T'], axis=1, keepdims=True)
                elif sp == 'clip':
                    E, Wm = D['emb'], st['W']
                else:
                    E = D['demb']
                    Wm = st['Wd'] if (D['space'] == 'dino' and st['Wd'] is not None) else \
                        protos(D['demb'], D['lb_demb'], D['lb_y'], st['pl'], st['conf'], C)
                Sm = Wm @ E.T                                      # [C, N]
                top = np.argsort(-Sm, 1)[:, :20]
                pur = {k: float(np.mean((y[top[:, :k]] == np.arange(C)[:, None]).mean(1))) for k in (5, 10, 20)}
                rows.append(dict(setting=s, iter=it, space=sp, actual=(sp == D['space']) or it == 0,
                                 purity5=100 * pur[5], purity10=100 * pur[10], purity20=100 * pur[20]))
                st.setdefault('ret', {})[sp] = top
    with open(os.path.join(OUT, 'A4_purity.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # purity curves
    fig, axs = plt.subplots(1, len(sets), figsize=(6.9, 1.8), squeeze=False)
    for j, s in enumerate(sets):
        ax = axs[0, j]; sp_act = Ds[s]['space']
        for k, ls in ((5, '-'), (10, '--'), (20, ':')):
            for sp, col in (('clip', '#1f77b4'), ('dino', '#ff7f0e')):
                rr = [r for r in rows if r['setting'] == s and (r['space'] == sp or (r['iter'] == 0 and sp == sp_act))]
                rr = sorted(rr, key=lambda r: r['iter'])
                if sp != sp_act:
                    rr = [r for r in rr if r['space'] == sp]
                ax.plot(range(len(rr)), [r[f'purity{k}'] for r in rr], ls, color=col, lw=0.9 if sp == sp_act else 0.6,
                        alpha=1 if sp == sp_act else 0.5, marker='o', ms=1.8)
        ax.set_xticks(range(len(STAGES))); ax.set_xticklabels(['birth'] + [f'{i//1024}k' for i in STAGES[1:]], fontsize=5.5)
        ax.set_title(DNAME[s] + f' (teacher: {"DINOv2" if sp_act == "dino" else "CLIP"})', fontsize=6.5, pad=2)
        if j == 0:
            ax.set_ylabel('macro purity@K (%)')
        style(ax)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color='k', ls=l) for l in ('-', '--', ':')] +
               [Line2D([], [], color=c) for c in ('#1f77b4', '#ff7f0e')],
               ['K=5', 'K=10', 'K=20', 'CLIP-space prototypes', 'DINOv2-space prototypes'], loc='lower center', ncol=5,
               frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
    save(fig, 'Fig_Prototype_Purity_Evolution'); plt.close(fig)
    # retrieval grids: 3 classes (RandomState(0)), rows = stages, 5 nearest pool images in the actual teacher space
    for s in sets:
        D = Ds[s]; nm = names(s); sp = D['space']; cls = np.random.RandomState(0).choice(D['C'], 3, replace=False)
        nr = len(STAGES); W_ = 6.9; lab = 0.42; cw = (W_ - lab) / 15; H = 0.18 + cw * nr
        fig = plt.figure(figsize=(W_, H))
        for g, c in enumerate(cls):
            fig.text((lab + cw * (5 * g + 2.5)) / W_, 1 - 0.08 / H, short(nm[c], 30), ha='center', fontsize=6.3, style='italic')
            for r, it in enumerate(STAGES):
                top = D[it]['ret'].get(sp if it else 'clip')[c][:5]
                if g == 0:
                    fig.text(0.38 * lab / W_, 1 - (0.18 + cw * (r + 0.5)) / H, 'birth' if it == 0 else f'{it//1024}k',
                             ha='center', va='center', fontsize=6)
                for k, i in enumerate(top):
                    ax = fig.add_axes([(lab + cw * (5 * g + k)) / W_ + 0.0015, 1 - (0.18 + cw * (r + 1)) / H + 0.002,
                                       cw / W_ * 0.94, cw / H * 0.94])
                    ax.imshow(crop(D['paths'][i])); ax.set_xticks([]); ax.set_yticks([])
                    for sp_ in ax.spines.values():
                        sp_.set_edgecolor(OK if D['y'][i] == c else BAD); sp_.set_linewidth(1.1)
        save(fig, f'Fig_Prototype_Retrieval_{s}'); plt.close(fig)


def a6(sets, Ds, plt):
    rows, dist = [], {}
    for s in sets:
        D = Ds[s]; y = D['y']; n = len(y)
        for it in STAGES[1:]:
            st = D[it]; ps, pt, pf = st['ps'], st['pt'], st['pf']
            s_ok, t_ok, f_ok = ps.argmax(1) == y, pt.argmax(1) == y, pf.argmax(1) == y
            rank = lambda p: (p > p[np.arange(n), y][:, None]).sum(1) + 1
            dp = pf[np.arange(n), y] - ps[np.arange(n), y]; dr = rank(ps) - rank(pf)
            seen = st['pl'] >= 0
            agree = float(np.mean(pf.argmax(1)[seen] == st['pl'][seen])) if seen.any() else float('nan')
            for name, m in (('T✓ S✗', t_ok & ~s_ok), ('S✓ T✗', s_ok & ~t_ok), ('both ✓', s_ok & t_ok), ('both ✗', ~s_ok & ~t_ok)):
                rows.append(dict(setting=s, iter=it, case=name, n=int(m.sum()), mean_dprob=float(dp[m].mean()) if m.any() else float('nan'),
                                 mean_drank=float(dr[m].mean()) if m.any() else float('nan'),
                                 fused_correct_pct=100 * float(f_ok[m].mean()) if m.any() else float('nan')))
                dist[(s, it, name)] = dp[m]
            rows.append(dict(setting=s, iter=it, case='summary', n=n,
                             mean_dprob=float('nan'), mean_drank=float('nan'),
                             fused_correct_pct=float('nan'),
                             teacher_to_fusion_success=100 * float(f_ok[t_ok & ~s_ok].mean()) if (t_ok & ~s_ok).any() else float('nan'),
                             student_retention=100 * float(f_ok[s_ok & ~t_ok].mean()) if (s_ok & ~t_ok).any() else float('nan'),
                             both_wrong_recovery=100 * float(f_ok[~s_ok & ~t_ok].mean()) if (~s_ok & ~t_ok).any() else float('nan'),
                             offline_vs_training_PL_agreement=100 * agree, alpha=st['alpha']))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, 'A6_fusion.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
    cases = ['T✓ S✗', 'S✓ T✗', 'both ✓', 'both ✗']; cols = plt.get_cmap('tab10').colors
    fig, axs = plt.subplots(1, len(sets), figsize=(6.9, 1.9), squeeze=False, sharey=True)
    for j, s in enumerate(sets):
        ax = axs[0, j]; pos = 0; ticks = []
        for g, it in enumerate(STAGES[1:]):
            for k, cname in enumerate(cases):
                v = dist[(s, it, cname)]
                if len(v) > 1:
                    vp = ax.violinplot([v], positions=[pos], widths=0.8, showmedians=True, showextrema=False)
                    vp['bodies'][0].set_facecolor(cols[k]); vp['bodies'][0].set_edgecolor('none'); vp['bodies'][0].set_alpha(0.75)
                    vp['cmedians'].set_color('k'); vp['cmedians'].set_linewidth(0.5)
                pos += 1
            ticks.append(pos - 2.5); pos += 1
        ax.axhline(0, color='0.5', lw=0.5, ls='--'); ax.set_xticks(ticks); ax.set_xticklabels([f'{i//1024}k' for i in STAGES[1:]])
        ax.set_title(DNAME[s], fontsize=6.5, pad=2); style(ax)
        if j == 0:
            ax.set_ylabel('Δ true-class prob. (fused − student)', fontsize=6)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=cols[k]) for k in range(4)], ['teacher ✓ student ✗', 'student ✓ teacher ✗',
               'both ✓', 'both ✗'], loc='lower center', ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.5)
    save(fig, 'Fig_Prediction_Fusion_Analysis'); plt.close(fig)
    # triptychs: 3 real cases (teacher ✓ student ✗ at the final stage, RandomState(0)); one shared class order (fused top-5)
    s = sets[0]; D = Ds[s]; st = D[STAGES[-1]]; y = D['y']; nm = names(s)
    m = np.where((st['pt'].argmax(1) == y) & (st['ps'].argmax(1) != y))[0]
    pick = np.random.RandomState(0).choice(m, min(3, len(m)), replace=False) if len(m) else []
    if len(pick):
        fig, axs = plt.subplots(len(pick), 4, figsize=(6.9, 1.25 * len(pick)), squeeze=False,
                                gridspec_kw={'width_ratios': [0.8, 1, 1, 1]})
        for r, i in enumerate(pick):
            order = np.argsort(-st['pf'][i])[:5]
            axs[r, 0].imshow(crop(D['paths'][i])); axs[r, 0].set_axis_off()
            axs[r, 0].set_title(short(nm[y[i]], 22), fontsize=5.5, pad=1.5, style='italic')
            for k, (lab, key) in enumerate((('student', 'ps'), ('teacher', 'pt'), ('fused', 'pf'))):
                ax = axs[r, k + 1]; p = st[key][i][order]
                ax.barh(range(5), p, color=[OK if c == y[i] else '0.65' for c in order], height=0.7)
                ax.set_yticks(range(5)); ax.set_yticklabels([short(nm[c], 16) for c in order], fontsize=5)
                ax.invert_yaxis(); ax.set_xlim(0, 1); style(ax)
                if r == 0:
                    ax.set_title(lab, fontsize=6.5, pad=2)
        fig.tight_layout(w_pad=0.4, h_pad=0.4)
        save(fig, f'Fig_Prediction_Fusion_Examples_{s}'); plt.close(fig)


def a7(sets, Ds, plt):
    def mstats(p):
        q = np.sort(p, 1); ent = -(p * np.log(p + 1e-12)).sum(1)
        return q[:, -1], ent, q[:, -1] - q[:, -2]
    rows, dists, curves = [], {}, []
    for s in sets:
        D = Ds[s]
        if D['space'] != 'dino':
            print(f'# A7 skip {s}: teacher space is CLIP (no DINOv2 calibration)', flush=True); continue
        for it in STAGES[1:]:
            st = D[it]; cos = D['demb'] @ st['Wd'].T
            sm = lambda z: (lambda e: e / e.sum(1, keepdims=True))(np.exp(z - z.max(1, keepdims=True)))
            ref = sm(100.0 * D['emb'] @ st['W'].T)
            dist = {'CLIP reference': ref, 'DINOv2, s = 100': sm(100.0 * cos), 'DINOv2, calibrated': sm(float(st['t']) * cos),
                    'DINOv2, + Sinkhorn': st['pt']}
            for k, p in dist.items():
                mp, ent, mg = mstats(p)
                rows.append(dict(setting=s, iter=it, dist=k, mean_maxprob=float(mp.mean()), mean_entropy=float(ent.mean()),
                                 mean_top12_margin=float(mg.mean())))
                if it == STAGES[-1]:
                    dists[(s, k)] = (mp, ent)
            pre = dist['DINOv2, calibrated'].argmax(1); post = st['pt'].argmax(1)
            dists[(s, 'freq', it)] = (np.sort(np.bincount(pre, minlength=D['C']))[::-1], np.sort(np.bincount(post, minlength=D['C']))[::-1])
            curves.append(dict(setting=s, iter=it, kappa=float(st['target']), s=float(st['t']),
                               calibrated_mean_maxprob=float(dist['DINOv2, calibrated'].max(1).mean()),
                               sinkhorn_mean_maxprob=float(st['pt'].max(1).mean())))
    if not rows:
        return
    for fn, rr in (('A7_sharpness.csv', rows), ('A7_calibration_curve.csv', curves)):
        with open(os.path.join(OUT, fn), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    ss = list(dict.fromkeys(r['setting'] for r in rows)); ks = ['CLIP reference', 'DINOv2, s = 100', 'DINOv2, calibrated', 'DINOv2, + Sinkhorn']
    cols = ['#7f7f7f', '#d62728', '#1f77b4', '#2ca02c']
    fig, axs = plt.subplots(3, len(ss), figsize=(6.9, 4.2), squeeze=False)
    for j, s in enumerate(ss):
        for k, nmk in enumerate(ks):
            mp, ent = dists[(s, nmk)]
            axs[0, j].hist(mp, bins=40, range=(0, 1), histtype='step', density=True, color=cols[k], lw=0.9)
            axs[1, j].hist(ent, bins=40, histtype='step', density=True, color=cols[k], lw=0.9)
        axs[0, j].set_title(DNAME[s], fontsize=6.5, pad=2); axs[0, j].set_xlabel('max prob.', fontsize=6)
        axs[1, j].set_xlabel('entropy', fontsize=6)
        cc = sorted([c for c in curves if c['setting'] == s], key=lambda c: c['iter']); x = range(len(cc))
        ax = axs[2, j]; ax.plot(x, [c['kappa'] for c in cc], '-o', ms=2, lw=0.9, color='#7f7f7f', label='κ (CLIP ref.)')
        ax.plot(x, [c['calibrated_mean_maxprob'] for c in cc], '--o', ms=2, lw=0.9, color='#1f77b4', label='calibrated mean max')
        ax.plot(x, [c['sinkhorn_mean_maxprob'] for c in cc], ':o', ms=2, lw=0.9, color='#2ca02c', label='after Sinkhorn')
        ax2 = ax.twinx(); ax2.plot(x, [c['s'] for c in cc], '-s', ms=2, lw=0.7, color='#9467bd'); ax2.set_ylabel('s', fontsize=6, color='#9467bd')
        ax2.tick_params(labelsize=5.5, length=2, width=0.5, colors='#9467bd')
        ax.set_xticks(list(x)); ax.set_xticklabels([f'{c["iter"]//1024}k' for c in cc]); ax.set_ylim(0, 1)
        for ax_ in axs[:, j]:
            style(ax_); ax_.set_yticks([]) if ax_ in (axs[0, j], axs[1, j]) else None
    fig.legend([plt.Line2D([], [], color=c) for c in cols], ks, loc='upper center', ncol=4, frameon=False, fontsize=6)
    axs[2, 0].legend(frameon=False, fontsize=5, loc='lower left')
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.6)
    save(fig, 'Fig_Sharpness_Calibration'); plt.close(fig)
    fig, axs = plt.subplots(1, len(ss), figsize=(6.9, 1.6), squeeze=False)
    for j, s in enumerate(ss):
        pre, post = dists[(s, 'freq', STAGES[-1])]; ax = axs[0, j]
        ax.plot(pre, color='#1f77b4', lw=0.9, label='before Sinkhorn'); ax.plot(post, color='#2ca02c', lw=0.9, label='after Sinkhorn')
        ax.axhline(len(Ds[s]['y']) / Ds[s]['C'], color='0.5', lw=0.5, ls='--')
        ax.set_title(DNAME[s], fontsize=6.5, pad=2); ax.set_xlabel('classes (sorted)', fontsize=6)
        if j == 0:
            ax.set_ylabel('# predicted', fontsize=6); ax.legend(frameon=False, fontsize=5.5)
        style(ax)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'Fig_Class_Balancing_Analysis'); plt.close(fig)


def a9(sets, Ds, plt):
    rows, per = [], {}
    for s in sets:
        D = Ds[s]; y = D['y']; st = D[STAGES[-1]]; ps, pt = st['ps'], st['pt']; n = len(y)
        sp, tp = ps.argmax(1), pt.argmax(1); bw = (sp != y) & (tp != y); same = bw & (sp == tp)
        conf = ps.max(1); rank = (ps > ps[np.arange(n), y][:, None]).sum(1) + 1
        pairs = collections.Counter(zip(y[bw].tolist(), sp[bw].tolist())); tot = max(int(bw.sum()), 1)
        cum = np.cumsum([c for _, c in pairs.most_common()]) / tot
        rows.append(dict(setting=s, student_acc=100 * float((sp == y).mean()), teacher_acc=100 * float((tp == y).mean()),
                         joint_err=100 * float(bw.mean()), same_wrong_pct=100 * float(same.sum() / tot),
                         joint_conf_same=float(conf[same].mean()), joint_conf_diff=float(conf[bw & ~same].mean()),
                         top2=100 * float((rank[bw] <= 2).mean()), top5=100 * float((rank[bw] <= 5).mean()),
                         pairs20=100 * float(cum[min(19, len(cum) - 1)]) if len(cum) else float('nan')))
        per[s] = dict(conf_same=conf[same], conf_diff=conf[bw & ~same], rank=rank[bw], cum=cum, pairs=pairs.most_common(20))
    with open(os.path.join(OUT, 'A9_residual.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cols = plt.get_cmap('tab10').colors
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 1.8))
    for k, s in enumerate(sets):
        P = per[s]
        axs[0].hist(P['conf_same'], bins=30, range=(0, 1), histtype='step', density=True, color=cols[k], lw=0.9, label=DNAME[s])
        axs[0].hist(P['conf_diff'], bins=30, range=(0, 1), histtype='step', density=True, color=cols[k], lw=0.7, ls=':')
        h = np.bincount(np.minimum(P['rank'], 11), minlength=12)[1:] / max(len(P['rank']), 1)
        axs[1].plot(range(1, 12), h, '-o', ms=1.8, lw=0.9, color=cols[k])
        axs[2].plot(np.arange(1, len(P['cum']) + 1), P['cum'], lw=0.9, color=cols[k])
    axs[0].set_xlabel('student confidence on joint errors\n(solid: same wrong class, dotted: different)', fontsize=5.8)
    axs[1].set_xlabel('true-class rank in student (11 = ≥11)', fontsize=5.8); axs[1].set_xticks([1, 2, 3, 5, 10])
    axs[2].set_xlabel('# (true, predicted) class pairs', fontsize=5.8); axs[2].set_xscale('log'); axs[2].set_ylabel('cum. share', fontsize=6)
    axs[0].legend(frameon=False, fontsize=5.5)
    for ax in axs:
        style(ax)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'Fig_Residual_Shared_Error_Analysis'); plt.close(fig)
    for s in sets:   # top-20 confused pairs heatmap (rows: true, cols: predicted)
        P = per[s]; nm = names(s)
        ts = list(dict.fromkeys(t for (t, _), _ in P['pairs'])); ps_ = list(dict.fromkeys(p for (_, p), _ in P['pairs']))
        M = np.zeros((len(ts), len(ps_)))
        for (t, p), c in P['pairs']:
            M[ts.index(t), ps_.index(p)] = c
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        ax.imshow(M, cmap='Reds'); ax.set_yticks(range(len(ts))); ax.set_yticklabels([short(nm[t], 18) for t in ts], fontsize=4.5)
        ax.set_xticks(range(len(ps_))); ax.set_xticklabels([short(nm[p], 18) for p in ps_], fontsize=4.5, rotation=90)
        ax.set_xlabel('predicted (student)', fontsize=6); ax.set_ylabel('true', fontsize=6)
        fig.tight_layout(); save(fig, f'Fig_Residual_Pairs_{s}'); plt.close(fig)


def a2(sets, Ds, plt):
    cols = ['Input', 'CLIP prototype', 'DINOv2 prototype', 'Student']
    rows = [(s, i) for s in sets for i in range(len(Ds[s]['P']['a2_idx']))]
    W_ = 3.4; lab = 0.16; cw = (W_ - lab) / 4; H = 0.14 + cw * len(rows)
    fig = plt.figure(figsize=(W_, H))
    for j, n in enumerate(cols):
        fig.text((lab + cw * (j + 0.5)) / W_, 1 - 0.07 / H, n, ha='center', va='center', fontsize=6.5)
    meta = []
    r0 = 0
    for s in sets:
        D = Ds[s]; P = D['P']; nm = names(s); k = len(P['a2_idx'])
        fig.text(0.4 * lab / W_, 1 - (0.14 + cw * (r0 + k / 2)) / H, DNAME[s] + f' ({"DINOv2" if D["space"] == "dino" else "CLIP"} teacher)',
                 rotation=90, ha='center', va='center', fontsize=6)
        for q, i in enumerate(P['a2_idx']):
            im = crop(D['paths'][i]); r = r0 + q; meta.append(dict(setting=s, image=str(D['paths'][i]), cls=nm[D['y'][i]]))
            for j in range(4):
                ax = fig.add_axes([(lab + cw * j) / W_, 1 - (0.14 + cw * (r + 1)) / H, cw / W_ * 0.97, cw / H * 0.97])
                ax.imshow(im); ax.set_axis_off()
                if j:
                    c = P[['a2_clip', 'a2_dino', 'a2_student'][j - 1]][q]; c = (c - c.min()) / (c.max() - c.min() + 1e-8)
                    ax.imshow(c, cmap='inferno', alpha=0.55, extent=(-0.5, 223.5, 223.5, -0.5), interpolation='bilinear', vmin=0, vmax=1)
        r0 += k
    json.dump(meta, open(os.path.join(OUT, 'A2_images.json'), 'w'), indent=1)
    save(fig, 'Fig_CrossPrior_Spatial_Response'); plt.close(fig)


def figs():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6.5, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
    sets = [s for s in a.settings.split(',') if os.path.exists(os.path.join(OUT, f'{s}__prep.npz'))]
    Ds = {s: load(s) for s in sets}
    for f in a.figs.split(','):
        print('==', f, flush=True)
        {'a2': a2, 'a3': a3, 'a4': a4, 'a6': a6, 'a7': a7, 'a9': a9}[f](sets, Ds, plt)


{'prep': prep, 'figs': figs}[a.mode]()
