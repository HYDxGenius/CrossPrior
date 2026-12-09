"""Offline, controlled prior-family analysis: ONE fixed student checkpoint, teachers rebuilt in each prior's space.

For a setting (seed-0 split) and each student checkpoint (EMA weights, model_best.pth):
  1. student predictions on the unlabelled pool (eval centre crop);
  2. for each prior: frozen image embeddings of the unlabelled pool and the labelled images; class prototypes built
     exactly as CrossPrior's growth step from THIS student's pseudo-labels (per class: confidence >= class median,
     mu_c = norm(norm(mean labelled) + norm(mean kept unlabelled))); teacher = nearest prototype;
  3. diagnostics with the pool's true labels (offline only, never used for training or selection):
     A_s, A_t, error correlation, joint error rate, same-class coupling, teacher correction / misguidance rate;
     residual errors of the student on joint errors: mean student confidence, true class in student top-2/3/5,
     share of joint errors covered by the 20 most frequent (true, predicted) class pairs.
usage: python tools/controlled_teacher.py --settings cub_200,cub_400 --students fm_last,zs3auto_last \
           --ckpt_roots A:B > outputs/controlled_teacher.tsv
"""
import argparse, collections, math, os, sys, types
import numpy as np, torch, torch.nn.functional as F, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'code')); os.chdir(os.path.join(REPO, 'code'))
from semilearn.algorithms.freematch.zs_match3 import dino_embeddings  # noqa: E402
from semilearn.core.utils import get_dataset, get_data_loader  # noqa: E402
from semilearn.nets import clip_vit_base_patch16_224_last  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--settings', default='cub_200,cub_400')
ap.add_argument('--students', default='fm_last,zs3auto_last')
ap.add_argument('--priors', default='clip_b16,clip_l14,vit_b_sup,dinov2_s,dinov2_b,dinov2_l,mae_b')
ap.add_argument('--ckpt_roots', default=os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench'))
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
a = ap.parse_args()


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


def embed(name, paths):
    e = dino_embeddings(paths, name=name)
    if e.dim() == 3:                      # timm forward_features may return tokens: use the CLS token
        e = F.normalize(e[:, 0], dim=-1)
    return e.float().cuda()


print('setting\tstudent\tprior\tA_s\tA_t\trho_err\tJER\tSEC\tTCR\tTMR\tres_conf\tres_top2\tres_top3\tres_top5\tres_pairs20', flush=True)
for s in a.settings.split(','):
    base = None
    for r in a.students.split(','):
        p = ckpt(r, s)
        if p is None:
            print(f'# skip {s} {r}: no checkpoint', flush=True); continue
        d = cfg(r, s); args = types.SimpleNamespace(**d); np.random.seed(args.seed)
        ds = get_dataset(args, 'freematch', args.dataset, args.num_labels, args.num_classes, percentage=-1,
                         data_dir=args.data_dir, include_lb_to_ulb=True)
        lb, ulb = ds['train_lb'], ds['train_ulb']
        if base is None:
            base = dict(up=list(ulb.data), uy=torch.as_tensor(np.asarray(ulb.targets)).cuda(),
                        lp=list(lb.data), ly=torch.as_tensor(np.asarray(lb.targets)).cuda(), emb={})
        # student on the unlabelled pool with the eval transform (the val dataset object carries it)
        ev = ds['eval']; ev.data, ev.targets = np.array(base['up']), np.asarray(base['uy'].cpu())
        dl = get_data_loader(args, ev, 128, data_sampler=None, num_workers=4, drop_last=False)
        sd = torch.load(p, map_location='cpu', weights_only=False)['ema_model']
        sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
        kw = {'vt_proj': d['vt_proj'], 'text_embed_dim': int(d.get('text_embed_dim', 512))} if d.get('vt_proj') else {}
        net = clip_vit_base_patch16_224_last(num_classes=int(d['num_classes']), **kw)
        net.load_state_dict(sd, strict=True); net = net.cuda().eval(); P = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for b in dl:
                P.append(net(b['x_lb'].cuda())['logits'].float().softmax(-1))
        P = torch.cat(P); del net; torch.cuda.empty_cache()
        y = base['uy']; conf, pl = P.max(1); Cn = P.shape[1]
        es = pl != y
        top = P.topk(5, dim=1).indices
        for pr in a.priors.split(','):
            if pr not in base['emb']:
                base['emb'][pr] = (embed(pr, base['up']), embed(pr, base['lp']))
            Eu, El = base['emb'][pr]
            W = torch.zeros(Cn, Eu.shape[1], device=Eu.device)
            for c in range(Cn):
                lm = El[base['ly'] == c]; sel = (pl == c).nonzero().squeeze(1)
                u = F.normalize(Eu[sel[conf[sel] >= conf[sel].median()]].mean(0), dim=0) if sel.numel() else 0
                W[c] = F.normalize(F.normalize(lm.mean(0), dim=0) + u, dim=0) if lm.numel() else u
            tp = (Eu @ W.T).argmax(1); et = tp != y
            As, At = 1 - es.float().mean().item(), 1 - et.float().mean().item()
            jer = (es & et).float().mean().item(); e1, e2 = 1 - As, 1 - At
            rho = (jer - e1 * e2) / math.sqrt(max(e1 * (1 - e1) * e2 * (1 - e2), 1e-12))
            bw = es & et
            sec = ((pl == tp) & bw).float().sum().item() / max(bw.sum().item(), 1)
            tcr = (es & ~et).float().sum().item() / max(es.sum().item(), 1)
            tmr = (~es & et).float().sum().item() / max((~es).sum().item(), 1)
            hit = lambda k: (top[bw][:, :k] == y[bw, None]).any(1).float().mean().item() if bw.any() else float('nan')
            pairs = collections.Counter(zip(y[bw].tolist(), pl[bw].tolist()))
            p20 = sum(n for _, n in pairs.most_common(20)) / max(bw.sum().item(), 1)
            rc = conf[bw].mean().item() if bw.any() else float('nan')
            print(f'{s}\t{r}\t{pr}\t{100*As:.1f}\t{100*At:.1f}\t{rho:.3f}\t{100*jer:.1f}\t{100*sec:.1f}\t{100*tcr:.1f}\t'
                  f'{100*tmr:.1f}\t{rc:.3f}\t{100*hit(2):.1f}\t{100*hit(3):.1f}\t{100*hit(5):.1f}\t{100*p20:.1f}', flush=True)
