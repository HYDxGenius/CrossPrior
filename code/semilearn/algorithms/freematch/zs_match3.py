"""ZSMatch3 (autoloop generation 3; zs_match2 options kept, defaults reproduce zsmatch2/v1).

New options:
  zs_prompts=ens   teacher text = normalised mean over 7 bird prompt templates (default single).
  zs_views=tta     teacher image embedding = mean over 5 crops x hflip of Resize(256) (default centre crop).
  zs_fusew=entropy per-sample fusion weight a_i = H_clf / (H_clf + H_zs) (the more confident view gets more weight;
                   default fixed zs_alpha).
  zs_fusew=reliab  per-step global fusion weight from label-free reliability estimates (N14): teacher accuracy a_t is
                   measured at every refine on the LABELED images with prototypes built from unlabeled PLs only; student
                   accuracy a_s is solved from the running student-teacher agreement (agree = a_s a_t +
                   (1-a_s)(1-a_t)/(C-1), assumes independent errors, so a_s is over-estimated when errors are shared);
                   a = w_t / (w_s + w_t) with log-odds weights w = log(a (C-1) / (1-a)). a = zs_alpha before the first refine.
  zs_dproto=K      (N15, with zs_space=dino) K sub-centre prototypes per class in DINO space: k-means (cosine, 20 it,
                   private generator seed 0, global RNG untouched) on the labelled images + confident PLs of the class;
                   class score = max cosine over its sub-centres. K=1 reproduces N13.
  zs_student_head  (with zs_anchor=frozen) adds the student's own zero-shot head feat@P vs T to the PL fusion as a third
                   view (weight zs_beta).

ZSMatch: SemiVisBooster (TextMatch) + a FROZEN zero-shot vision-language view for pseudo labels.

Motivation (diag/, seed 0): at 1-2 labels/class the trained classifier's pseudo labels are 18-34% correct while FreeMatch
accepts ~99% of them; the learned text anchors agree with the classifier on 97-100% of samples (no independent signal);
a frozen CLIP zero-shot head is 55.8% correct on the same pool and agrees with the classifier on only 16-22% of samples.

The zero-shot view is computed ONCE at start (centre crop, fixed prompt) for every unlabeled image and never trained.
zs_mode:
  fuse      pseudo-label distribution = normalise(p_clf^(1-a) * p_zs^a); FreeMatch threshold / mask on the fused dist.
  gate      FreeMatch as usual, mask additionally requires argmax p_clf == argmax p_zs.
  fuse_gate both.
Everything else (losses, weights, schedule) is TextMatch unchanged. Labels of unlabeled data are used for LOGGING ONLY.

Autoloop extensions (default off = v1 behaviour):
  zs_anchor=frozen    contrastive alignment against the FROZEN teacher language space: student feat -> frozen CLIP visual.proj
                      vs frozen prompt embeddings (instead of SVB's learned projection of B/32 name embeddings), so the
                      anchors cannot co-adapt with the classifier.
  zs_refine_every=K   transductive teacher: every K iters the zero-shot class prototypes are rebuilt as
                      normalise(t_c + mean of frozen-CLIP image embeddings currently pseudo-labelled c with above-median
                      confidence for that class); the teacher view p_zs is recomputed from the cached embeddings.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from semilearn.core.utils import ALGORITHMS
FGSSL_WEIGHTS = os.environ.get('FGSSL_WEIGHTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../weights'))
from semilearn.algorithms.utils import SSL_Argument
from .text_match import TextMatch, entropy_loss, compute_contrastive_loss, orthogonal_regularization

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


TEMPL = ['a photo of a {}, a type of bird.', 'a photo of the {}, a type of bird.', 'a close-up photo of a {}, a type of bird.',
         'a bird photo of a {}.', 'a photo of a {}, a small bird.', 'a cropped photo of a {}, a type of bird.',
         'a photo of a {} in the wild.']


@torch.no_grad()
def zero_shot_probs(paths, class_names, weights, prompt, img_size=224, crop_ratio=0.875, bs=128, prompts='single',
                    views='centre'):
    import open_clip
    sd = torch.load(weights, map_location='cpu', weights_only=False)
    sd = sd['state_dict'] if isinstance(sd, dict) and 'state_dict' in sd else sd
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
    m = open_clip.create_model('ViT-B-16', pretrained=None, force_quick_gelu=True)
    m.load_state_dict(sd, strict=True)
    m = m.cuda().eval()
    tok = open_clip.get_tokenizer('ViT-B-16')
    if prompts == 'ens':
        T = torch.stack([F.normalize(m.encode_text(tok([t.format(c) for c in class_names]).cuda()).float(), dim=-1)
                         for t in TEMPL])
        T = F.normalize(T.mean(0), dim=-1)
    else:
        T = F.normalize(m.encode_text(tok([prompt.format(c) for c in class_names]).cuda()).float(), dim=-1)
    nrm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    tf = transforms.Compose([transforms.Resize(int(img_size / crop_ratio)), transforms.CenterCrop(img_size),
                             transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    out, emb = [], []
    for i in range(0, len(paths), bs):
        if views == 'tta':
            f = []
            for p in paths[i:i + bs]:
                r = transforms.Resize(int(img_size / crop_ratio))(Image.open(p).convert('RGB'))
                v = list(transforms.FiveCrop(img_size)(r)); v = v + [u.transpose(Image.FLIP_LEFT_RIGHT) for u in v]
                with torch.autocast('cuda', dtype=torch.float16):
                    e = m.encode_image(torch.stack([nrm(u) for u in v]).cuda())
                f.append(F.normalize(F.normalize(e.float(), dim=-1).mean(0), dim=0))
            f = torch.stack(f)
        else:
            x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + bs]]).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                f = m.encode_image(x)
            f = F.normalize(f.float(), dim=-1)
        out.append((100.0 * f @ T.T).softmax(-1).cpu()); emb.append(f.cpu())
    P = sd['visual.proj'].float().clone()
    del m
    torch.cuda.empty_cache()
    return torch.cat(out), torch.cat(emb), T.cpu(), P


def dino_embeddings(paths, bs=128, name='dinov2_b'):
    """Frozen foreign-prior image embeddings (no text), centre crop 224, L2-normalised. Default: DINOv2-B/14 CLS.
    Other priors (prior-family ablation): dinov2_s / dinov2_l (DINOv2 CLS), clip_b16 (the CLIP zero-shot teacher's image tower, same
    prior as the student), clip_l14 (open_clip OpenAI ViT-L/14), vit_b_sup (timm vit_base_patch16_224, supervised
    ImageNet), mae_b (official MAE ViT-B/16 pre-trained encoder, mae_pretrain_vit_base.pth in FGSSL_WEIGHTS)."""
    IMN = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if name.startswith('dinov2'):
        from semilearn.nets.dinov2_ext.dinov2 import DINOv2
        size = {'dinov2_s': 'small', 'dinov2_b': 'base', 'dinov2_l': 'large'}[name]
        m = DINOv2(size)
        m.load_state_dict(torch.load(os.path.join(FGSSL_WEIGHTS, f'dinov2_{size}.pth'), map_location='cpu'), strict=True)
        fwd, norm, rs = (lambda x: m.forward_features(x)['x_norm_clstoken']), IMN, 256
    elif name in ('clip_b16', 'clip_l14'):
        import open_clip
        if name == 'clip_b16':
            m = open_clip.create_model('ViT-B-16', pretrained=None, force_quick_gelu=True)
            m.load_state_dict(torch.load(os.path.join(FGSSL_WEIGHTS, 'openai_clip_vit_b16_openclip.pt'),
                                         map_location='cpu', weights_only=False), strict=True)
        else:
            m = open_clip.create_model('ViT-L-14', pretrained='openai', force_quick_gelu=True)
        fwd, norm, rs = m.encode_image, (CLIP_MEAN, CLIP_STD), 256
    elif name in ('vit_b_sup', 'mae_b'):
        import timm
        if name == 'vit_b_sup':
            m = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
            norm = (tuple(m.default_cfg['mean']), tuple(m.default_cfg['std']))
        else:
            m = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
            sd = torch.load(os.path.join(FGSSL_WEIGHTS, 'mae_pretrain_vit_base.pth'), map_location='cpu')['model']
            r = m.load_state_dict(sd, strict=False)
            assert not [k for k in r.missing_keys if not k.startswith('head')], r.missing_keys
            norm = IMN
        fwd, rs = m.forward_features, 256
    else:
        raise ValueError(name)
    m = m.cuda().eval()
    tf = transforms.Compose([transforms.Resize(rs), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize(*norm)])
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            x = torch.stack([tf(Image.open(q).convert('RGB')) for q in paths[i:i + bs]]).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                out.append(F.normalize(fwd(x).float(), dim=-1).cpu())
    del m
    torch.cuda.empty_cache()
    return torch.cat(out)


@ALGORITHMS.register('zsmatch3')
class ZSMatch3(TextMatch):
    def __init__(self, args, net_builder, tb_log=None, logger=None):
        super().__init__(args, net_builder, tb_log, logger)
        assert not self.apply_mixup, 'zsmatch keeps the TextMatch default apply_mixup=False'
        self.zs_mode, self.zs_alpha = args.zs_mode, float(args.zs_alpha)
        self.rel_at, self.rel_agree, self.rel_a = None, None, float(args.zs_alpha)
        assert self.zs_mode in ('fuse', 'gate', 'fuse_gate')
        from semilearn.datasets import class_names_for
        cn = class_names_for(args)
        ulb = self.dataset_dict['train_ulb']
        zp, emb, T, P = zero_shot_probs(list(ulb.data), [cn[k] for k in sorted(cn)], args.zs_weights, args.zs_prompt,
                                        args.img_size, args.crop_ratio, prompts=args.zs_prompts, views=args.zs_views)
        self.zs_lp_alpha, self.zs_lp_k = float(args.zs_lp_alpha), int(args.zs_lp_k)
        self.zs_fusew, self.zs_student_head, self.zs_beta = args.zs_fusew, bool(args.zs_student_head), float(args.zs_beta)
        assert self.zs_fusew in ('fixed', 'entropy', 'reliab') and not (self.zs_student_head and args.zs_anchor != 'frozen')
        self.zs_p, self.zs_emb, self.zs_T, self.zs_P = (t.cuda(self.gpu) for t in (zp, emb, T, P))
        self.zs_anchor, self.zs_refine_every = args.zs_anchor, int(args.zs_refine_every)
        assert self.zs_anchor in ('learned', 'frozen')
        self.zs_lp_seeds = bool(args.zs_lp_seeds)
        if self.zs_lp_seeds:  # labelled images as clamped one-hot seeds in the LP graph (as in the offline val check)
            lb = self.dataset_dict['train_lb']
            _, lemb, _, _ = zero_shot_probs(list(lb.data), [cn[k] for k in sorted(cn)], args.zs_weights, args.zs_prompt,
                                            args.img_size, args.crop_ratio, prompts=args.zs_prompts, views=args.zs_views)
            self.zs_lb_emb = lemb.cuda(self.gpu)
            self.zs_lb_y = F.one_hot(torch.as_tensor(np.asarray(lb.targets), dtype=torch.long),
                                     T.shape[0]).float().cuda(self.gpu)
        self.zs_lp_calib = bool(args.zs_lp_calib)
        self.zs_teacher = args.zs_teacher
        assert self.zs_teacher in ('proto', 'linear')
        self.zs_space = args.zs_space; self.zs_dproto = int(args.zs_dproto)
        assert self.zs_space in ('clip', 'dino', 'auto')
        if self.zs_space == 'auto':  # adaptive teacher space, decided once before training from the LABELLED images only
            self.zs_space = self.choose_space(args, cn, zp, emb, T)
        self.zs_filter, self.zs_lb_in_proto = args.zs_filter, bool(args.zs_lb_in_proto)
        self.zs_calib, self.zs_refine_stop, self.zs_knn = args.zs_calib, int(args.zs_refine_stop), int(args.zs_knn)
        self.zs_birth, self.zs_refine_space = args.zs_birth, args.zs_refine_space
        assert self.zs_filter in ('median', 'all', 'top25') and self.zs_calib in ('match', 'fixed', 'student')
        self.zs_alpha_sched = getattr(args, 'zs_alpha_sched', 'fixed')
        assert self.zs_birth in ('clip', 'dino', 'joint') and self.zs_refine_space in ('clip', 'student')
        assert self.zs_birth == 'clip' or self.zs_space == 'dino', 'zs_birth=dino/joint needs zs_space=dino'
        assert self.zs_refine_space == 'clip' or self.zs_space == 'clip', 'zs_refine_space=student needs zs_space=clip'
        self.zs_kappa0 = zp.max(1).values.mean().item()   # CLIP zero-shot mean max-prob (a scalar, no labels)
        self.stu_maxp = None
        if self.zs_space == 'dino':  # refine the teacher in a feature space with different (self-supervised) pretraining
            lb = self.dataset_dict['train_lb']
            self.zs_demb = dino_embeddings(list(ulb.data), name=args.zs_foreign).cuda(self.gpu)
            self.zs_lb_demb = dino_embeddings(list(lb.data), name=args.zs_foreign).cuda(self.gpu)
            self.zs_lb_dy = torch.as_tensor(np.asarray(lb.targets), dtype=torch.long).cuda(self.gpu)
            if self.zs_birth in ('dino', 'joint'):  # dino: born from labelled-only foreign prototypes (no class names)
                C = self.zs_p.shape[1]
                Wb = torch.stack([F.normalize(self.zs_lb_demb[self.zs_lb_dy == c].mean(0), dim=0) for c in range(C)])
                pd = self.calibrate(self.zs_demb @ Wb.T, self.zs_kappa0)
                if self.zs_birth == 'joint':  # joint: product of the language zero-shot and the foreign-prototype dists
                    pd = self.calibrate(torch.log(self.zs_p.float() + 1e-8) + torch.log(pd.float() + 1e-8),
                                        self.zs_kappa0).to(self.zs_p.dtype)
                self.zs_p = pd
        self.zs_balance = bool(args.zs_balance)
        if self.zs_balance:  # class-balanced teacher (Sinkhorn, uniform class marginals; offline val 53.9 -> 59.3 @200)
            self.zs_p = self.sinkhorn(self.zs_p)
        if self.zs_lp_alpha > 0:  # smoothed teacher from the start (offline val: 53.9 -> 58.5 at 200 labels)
            self.zs_p = self.propagate(self.zs_p)
        n = len(ulb.data)
        if self.zs_refine_space == 'student':  # student features mapped by the frozen CLIP projection; unseen = zero-shot teacher
            self.stu_mem = self.zs_emb.clone()
        self.pl_mem = torch.full((n,), -1, dtype=torch.long, device=self.zs_p.device)
        self.conf_mem = torch.zeros(n, device=self.zs_p.device)
        self.ulb_targets = torch.as_tensor(np.asarray(ulb.targets), dtype=torch.long).cuda(self.gpu)
        zacc = (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()
        self.print_fn('zsmatch: mode=%s alpha=%.2f zero-shot view on %d unlabeled images, acc %.4f (logging only)'
                      % (self.zs_mode, self.zs_alpha, len(ulb.data), zacc))
        # optional state dumps for offline figures (zs_dump_at, e.g. "0,2048,8192,20480"); training is unchanged
        self.zs_dump_at = {int(x) for x in str(getattr(args, 'zs_dump_at', '') or '').split(',') if x.strip()}
        self.zs_dump_dir = getattr(args, 'zs_dump_dir', '') or os.path.join(args.save_dir, args.save_name, 'dumps')
        if self.zs_dump_at:
            self.zs_zp_raw = zp.half()   # language-birth zero-shot probabilities before balancing

    @torch.no_grad()
    def choose_space(self, args, cn, zp, emb, T):
        """zs_space=auto: pseudo-label the unlabelled pool with the (balanced) CLIP zero-shot teacher, keep the
        above-median-confidence images per class, build ULB-ONLY prototypes in the CLIP space (t_c + mean image emb, as
        refine_teacher) and in the foreign space (mean DINO emb), and keep the space whose nearest-prototype classifier
        is more accurate on the labelled images (never used to build these prototypes). No val/test/ulb labels used."""
        lb = self.dataset_dict['train_lb']; ulb = self.dataset_dict['train_ulb']
        _, lemb, _, _ = zero_shot_probs(list(lb.data), [cn[k] for k in sorted(cn)], args.zs_weights, args.zs_prompt,
                                        args.img_size, args.crop_ratio, prompts=args.zs_prompts, views=args.zs_views)
        ly = torch.as_tensor(np.asarray(lb.targets), dtype=torch.long)
        du, dl = dino_embeddings(list(ulb.data), name=args.zs_foreign), dino_embeddings(list(lb.data), name=args.zs_foreign)
        p0 = self.sinkhorn(zp.float()) if int(args.zs_balance) else zp.float()
        conf, pl = p0.max(1)
        Tn = F.normalize(T.float().cpu(), dim=1); E = emb.float().cpu()
        Wc, Wd = Tn.clone(), torch.zeros(Tn.shape[0], du.shape[1])
        for c in range(Tn.shape[0]):
            sel = (pl == c).nonzero().squeeze(1)
            if sel.numel() == 0:
                continue
            keep = sel[conf[sel] >= conf[sel].median()]
            Wc[c] = F.normalize(Tn[c] + F.normalize(E[keep].mean(0), dim=0), dim=0)
            Wd[c] = F.normalize(du[keep].float().mean(0), dim=0)
        ac = ((lemb.float().cpu() @ Wc.T).argmax(1) == ly).float().mean().item()
        ad = ((dl.float() @ Wd.T).argmax(1) == ly).float().mean().item()
        space = 'dino' if ad > ac else 'clip'
        self.print_fn('zsmatch auto space: labelled-set acc of ulb-only prototypes clip %.4f vs %s %.4f -> %s'
                      % (ac, args.zs_foreign, ad, space))
        return space

    def _keep(self, c):
        """Unlabelled images used for class c's prototype (zs_filter): confidence >= median (default), all, top 25%."""
        sel = (self.pl_mem == c).nonzero().squeeze(1)
        if sel.numel() == 0 or self.zs_filter == 'all':
            return sel
        cf = self.conf_mem[sel]
        return sel[cf >= (cf.median() if self.zs_filter == 'median' else cf.quantile(0.75))]

    @staticmethod
    @torch.no_grad()
    def calibrate(cos, target, lo=1.0, hi=1000.0):
        """softmax(t * cos) with t found by bisection so that the mean max-prob equals target (argmax unchanged)."""
        for _ in range(40):
            t = (lo * hi) ** 0.5
            lo, hi = (t, hi) if (t * cos).softmax(-1).max(-1).values.mean().item() < target else (lo, t)
        return (t * cos).softmax(-1)

    @staticmethod
    @torch.no_grad()
    def sinkhorn(p, it=50):
        # rescale columns to equal class mass (N/C) and rows to sum 1; argmax-preserving only up to the balance constraint
        q = p.clone()
        for _ in range(it):
            q = q / q.sum(0, keepdim=True).clamp(min=1e-12) * (q.shape[0] / q.shape[1])
            q = q / q.sum(1, keepdim=True).clamp(min=1e-12)
        return q

    @torch.no_grad()
    def propagate(self, Y0, it=30):
        # label propagation (Zhou et al. 2004) on a symmetric kNN graph of the frozen CLIP image embeddings;
        # k / alpha fixed from the offline VAL check (diag/teacher_transductive.json: k=10, a=0.8 best for the zs prior)
        nl = 0
        if getattr(self, 'zs_lp_seeds', False):
            nl = self.zs_lb_y.shape[0]; Y0 = torch.cat([self.zs_lb_y, Y0])
        if not hasattr(self, '_lpW'):
            E = torch.cat([self.zs_lb_emb, self.zs_emb]) if nl else self.zs_emb
            S = E @ E.T; S.fill_diagonal_(-1)
            v, ix = S.topk(self.zs_lp_k, dim=1)
            W = torch.zeros_like(S).scatter_(1, ix, v.clamp(min=0) ** 3); W = W + W.T
            d = W.sum(1).clamp(min=1e-8).rsqrt(); self._lpW = d[:, None] * W * d[None]
        Fm = Y0.clone()
        for _ in range(it):
            Fm = self.zs_lp_alpha * self._lpW @ Fm + (1 - self.zs_lp_alpha) * Y0
            if nl:
                Fm[:nl] = Y0[:nl]
        Fm = Fm[nl:]
        Fm = Fm / Fm.sum(1, keepdim=True).clamp(min=1e-8)
        if getattr(self, 'zs_lp_calib', False):
            Fm = self.match_sharpness(Fm, Y0[nl:].max(1).values.mean().item())
        return Fm

    @staticmethod
    @torch.no_grad()
    def match_sharpness(q, target, iters=30):
        # LP flattens the teacher (mean max-prob 0.52 -> 0.32, diag/teacher_balanced.json), which weakens it inside the
        # log-linear fusion and the FreeMatch threshold. Re-sharpen q^g (g found by bisection) so its mean max-prob equals
        # that of the pre-LP teacher; argmax (hence teacher accuracy) is unchanged.
        lq = q.clamp(min=1e-12).log()
        lo, hi = 1.0, 64.0
        for _ in range(iters):
            g = 0.5 * (lo + hi)
            m = (g * lq).softmax(1).max(1).values.mean().item()
            lo, hi = (g, hi) if m < target else (lo, g)
        return (0.5 * (lo + hi) * lq).softmax(1)

    @torch.no_grad()
    def fit_linear(self, W0, steps=100, lr=1e-2, lam=1.0):
        # Cosine linear probe on FROZEN CLIP image embeddings, fitted to the confident memory pseudo-labels
        # (same top-half-per-class selection as the prototypes), class-balanced CE, pulled towards the prototype W0.
        # Same temperature (100) as the prototype teacher, so only the decision boundaries change, not the sharpness.
        C = W0.shape[0]
        idx = []
        for c in range(C):
            sel = (self.pl_mem == c).nonzero().squeeze(1)
            if sel.numel() == 0:
                continue
            cf = self.conf_mem[sel]
            idx.append(sel[cf >= cf.median()])
        idx = torch.cat(idx)
        X = self.zs_emb[idx].float().detach()
        y = self.pl_mem[idx]
        cnt = torch.bincount(y, minlength=C).float().clamp(min=1)
        w = (1.0 / cnt)[y]
        w = w / w.sum()
        W0 = F.normalize(W0.float().detach(), dim=1)
        W = W0.clone().requires_grad_(True)
        opt = torch.optim.Adam([W], lr=lr)
        with torch.enable_grad():
            for _ in range(steps):
                Wn = F.normalize(W, dim=1)
                ce = (F.cross_entropy(100.0 * X @ Wn.T, y, reduction='none') * w).sum()
                reg = (1.0 - (Wn * W0).sum(1)).mean()
                loss = ce + lam * reg
                opt.zero_grad()
                loss.backward()
                opt.step()
        return F.normalize(W.detach(), dim=1).to(self.zs_emb.dtype)

    def refine_teacher(self):
        C = self.zs_T.shape[0]
        W = self.zs_T.clone(); used = 0
        E = self.stu_mem if self.zs_refine_space == 'student' else self.zs_emb
        for c in range(C):
            keep = self._keep(c)
            if keep.numel() == 0:
                continue
            W[c] = F.normalize(F.normalize(self.zs_T[c], dim=0) + F.normalize(E[keep].mean(0), dim=0), dim=0)
            used += 1
        self.zs_p = (100.0 * E @ W.T).softmax(-1)
        self._dump_W = W
        if getattr(self, 'zs_space', 'clip') == 'dino':
            cacc = (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()
            target = self.zs_p.max(1).values.mean().item() if self.zs_birth == 'clip' else self.zs_kappa0
            if self.zs_calib == 'student' and self.stu_maxp is not None:
                target = self.stu_maxp
            Wd = torch.zeros(C, self.zs_demb.shape[1], device=self.zs_demb.device)
            for c in range(C):
                v = torch.zeros(self.zs_demb.shape[1], device=self.zs_demb.device)
                lbc = self.zs_lb_dy == c
                if self.zs_lb_in_proto and lbc.any():
                    v = v + F.normalize(self.zs_lb_demb[lbc].mean(0), dim=0)
                keep = self._keep(c)
                if keep.numel() > 0:
                    v = v + F.normalize(self.zs_demb[keep].mean(0), dim=0)
                Wd[c] = F.normalize(v, dim=0)
            if getattr(self, 'zs_fusew', 'fixed') == 'reliab':  # label-free wrt ulb/val: LABELED images, ulb-only protos
                Wu = torch.zeros_like(Wd)
                for c in range(C):
                    sel = self.pl_mem == c
                    if sel.sum() > 0:
                        cf = self.conf_mem[sel]
                        keep = sel.nonzero().squeeze(1)[cf >= cf.median()]
                        Wu[c] = F.normalize(self.zs_demb[keep].mean(0), dim=0)
                self.rel_at = ((self.zs_lb_demb @ Wu.T).argmax(1) == self.zs_lb_dy).float().mean().item()
            cosm = self.zs_demb @ Wd.T
            if self.zs_knn > 0:  # capacity ablation: mean of the k most similar class members (self excluded)
                km = torch.full_like(cosm, -2.0)
                for c in range(C):
                    keep = self._keep(c)
                    S = self.zs_demb @ self.zs_demb[keep].T
                    S[keep, torch.arange(len(keep), device=S.device)] = -2.0
                    if self.zs_lb_in_proto:
                        S = torch.cat([S, self.zs_demb @ self.zs_lb_demb[self.zs_lb_dy == c].T], 1)
                    if S.shape[1] > 0:
                        km[:, c] = S.topk(min(self.zs_knn, S.shape[1]), dim=1).values.mean(1)
                self.print_fn('zsmatch knn @%d: k=%d, ncm acc %.4f -> knn acc %.4f (logging only)'
                              % (self.it, self.zs_knn, (cosm.argmax(1) == self.ulb_targets).float().mean().item(),
                                 (km.argmax(1) == self.ulb_targets).float().mean().item()))
                cosm = km
            if int(getattr(self, 'zs_dproto', 1)) > 1:
                K = int(self.zs_dproto); g = torch.Generator(device='cpu').manual_seed(0)
                cm = torch.full_like(cosm, -2.0)
                for c in range(C):
                    xs = [self.zs_lb_demb[self.zs_lb_dy == c]]
                    sel = self.pl_mem == c
                    if sel.sum() > 0:
                        cf = self.conf_mem[sel]
                        xs.append(self.zs_demb[sel.nonzero().squeeze(1)[cf >= cf.median()]])
                    X = torch.cat(xs)
                    if len(X) <= K:
                        cm[:, c] = cosm[:, c]; continue
                    Cc = X[torch.randperm(len(X), generator=g)[:K].to(X.device)]
                    for _ in range(20):
                        a = (X @ Cc.T).argmax(1)
                        Cc = torch.stack([F.normalize(X[a == j].mean(0), dim=0) if (a == j).any() else Cc[j] for j in range(K)])
                    cm[:, c] = (self.zs_demb @ Cc.T).max(1).values
                self.print_fn('zsmatch dino mproto @%d: K=%d, ncm acc %.4f -> mproto acc %.4f (logging only)'
                              % (self.it, K, (cosm.argmax(1) == self.ulb_targets).float().mean().item(),
                                 (cm.argmax(1) == self.ulb_targets).float().mean().item()))
                cosm = cm
            lo, hi = (100.0, 100.0) if self.zs_calib == 'fixed' else (1.0, 1000.0)  # matched to the CLIP-space mean max-prob
            for _ in range(40):
                t = (lo * hi) ** 0.5
                lo, hi = (t, hi) if (t * cosm).softmax(-1).max(-1).values.mean().item() < target else (lo, t)
            self.zs_p = (t * cosm).softmax(-1)
            self._dump_Wd, self._dump_t, self._dump_target = Wd, t, target
            self.print_fn('zsmatch dino teacher @%d: clip-space acc %.4f -> dino-space acc %.4f, T %.1f (pre-balance, logging only)'
                          % (self.it, cacc, (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item(), t))
        if getattr(self, 'zs_teacher', 'proto') == 'linear':
            pacc = (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()
            W = self.fit_linear(W)
            self.zs_p = (100.0 * self.zs_emb @ W.T).softmax(-1)
            self.print_fn('zsmatch linear teacher @%d: proto acc %.4f -> linear acc %.4f (pre-balance, logging only)'
                          % (self.it, pacc, (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()))
        if getattr(self, 'zs_balance', False):
            self.zs_p = self.sinkhorn(self.zs_p)
        if self.zs_lp_alpha > 0:
            self.zs_p = self.propagate(self.zs_p)
        acc = (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()
        self.print_fn('zsmatch refine @%d: %d/%d classes updated, teacher acc %.4f (logging only)' % (self.it, used, C, acc))
        if getattr(self, 'zs_fusew', 'fixed') == 'reliab' and self.rel_at is not None:
            self.print_fn('zsmatch reliab @%d: a_t_hat %.4f (labeled, ulb-only protos), agree_ema %s, a_s_hat %s, fusion a %.3f'
                          % (self.it, self.rel_at, self.rel_agree, getattr(self, 'rel_as', None), self.rel_a))

    @torch.no_grad()
    def dump_state(self, it):
        os.makedirs(self.zs_dump_dir, exist_ok=True)
        d = dict(it=it, space=self.zs_space, alpha=float(self.fuse_alpha()), kappa0=self.zs_kappa0,
                 zs_p=self.zs_p.half().cpu(), pl_mem=self.pl_mem.cpu(), conf_mem=self.conf_mem.half().cpu(),
                 W=getattr(self, '_dump_W', None), Wd=getattr(self, '_dump_Wd', None), t=getattr(self, '_dump_t', None),
                 target=getattr(self, '_dump_target', None),
                 ema={k: (v.half() if v.is_floating_point() else v).cpu() for k, v in self.ema_model.state_dict().items()})
        if it == min(self.zs_dump_at):   # static tensors once
            ulb = self.dataset_dict['train_ulb']; lb = self.dataset_dict['train_lb']
            d.update(zp_raw=self.zs_zp_raw.cpu(), emb=self.zs_emb.half().cpu(), T=self.zs_T.cpu(),
                     ulb_paths=list(ulb.data), ulb_y=self.ulb_targets.cpu(), lb_paths=list(lb.data),
                     lb_y=torch.as_tensor(np.asarray(lb.targets)))
            if self.zs_space == 'dino':
                d.update(demb=self.zs_demb.half().cpu(), lb_demb=self.zs_lb_demb.half().cpu())
        d = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()}
        torch.save(d, os.path.join(self.zs_dump_dir, f'state_{it}.pt'))
        self.print_fn('zsmatch dump @%d -> %s' % (it, self.zs_dump_dir))

    def fuse_alpha(self):
        """Teacher weight a of the fused PL (zs_alpha_sched). fixed: zs_alpha. step:I:A0: A0 before iteration I, zs_alpha after.
        lin:I0:I1:A0: A0 until I0, linear to zs_alpha at I1. off:I: zs_alpha until I, 0 after (teacher retired from the PL)."""
        s = self.zs_alpha_sched
        if s == 'fixed':
            return self.zs_alpha
        k = s.split(':')
        if k[0] == 'step':
            return float(k[2]) if self.it < int(k[1]) else self.zs_alpha
        if k[0] == 'lin':
            i0, i1, a0 = int(k[1]), int(k[2]), float(k[3])
            r = min(max((self.it - i0) / max(i1 - i0, 1), 0.0), 1.0)
            return a0 + r * (self.zs_alpha - a0)
        if k[0] == 'off':
            return self.zs_alpha if self.it < int(k[1]) else 0.0
        raise ValueError(s)

    def train_step(self, x_lb, y_lb, idx_ulb, x_ulb_w, x_ulb_s):
        if self.zs_refine_every > 0 and self.it > 0 and self.it % self.zs_refine_every == 0 and \
                (self.zs_refine_stop <= 0 or self.it <= self.zs_refine_stop):
            self.refine_teacher()
        if self.zs_dump_at and self.it in self.zs_dump_at:
            self.dump_state(self.it)
        num_lb = y_lb.shape[0]
        projected_text_embeds_bank = self.model.module.projector(text_embs=self.text_embeddings_bank)
        ortho_loss = orthogonal_regularization(projected_text_embeds_bank)
        with self.amp_cm():
            if self.use_cat:
                inputs = torch.cat((x_lb, x_ulb_w, x_ulb_s))
                outputs = self.model(inputs)
                logits_x_lb = outputs['logits'][:num_lb]
                logits_x_ulb_w, logits_x_ulb_s = outputs['logits'][num_lb:].chunk(2)
                feats_x_lb = outputs['feat'][:num_lb]
                feats_x_ulb_w, feats_x_ulb_s = outputs['feat'][num_lb:].chunk(2)
            else:
                outs_x_lb = self.model(x_lb)
                logits_x_lb, feats_x_lb = outs_x_lb['logits'], outs_x_lb['feat']
                outs_x_ulb_s = self.model(x_ulb_s)
                logits_x_ulb_s, feats_x_ulb_s = outs_x_ulb_s['logits'], outs_x_ulb_s['feat']
                with torch.no_grad():
                    outs_x_ulb_w = self.model(x_ulb_w)
                    logits_x_ulb_w, feats_x_ulb_w = outs_x_ulb_w['logits'], outs_x_ulb_w['feat']
            feat_dict = {'x_lb': feats_x_lb, 'x_ulb_w': feats_x_ulb_w, 'x_ulb_s': feats_x_ulb_s}
            sup_loss = self.ce_loss(logits_x_lb, y_lb, reduction='mean')

            # ---- zsmatch: frozen zero-shot view ----
            p_zs = self.zs_p[idx_ulb]
            lw = logits_x_ulb_w.detach().float()
            with torch.no_grad():
                if self.zs_refine_space == 'student':
                    self.stu_mem[idx_ulb] = F.normalize(feats_x_ulb_w.detach().float() @ self.zs_P, dim=-1).to(self.stu_mem.dtype)
                if self.zs_calib == 'student':
                    mp = lw.softmax(-1).max(-1).values.mean().item()
                    self.stu_maxp = mp if self.stu_maxp is None else 0.99 * self.stu_maxp + 0.01 * mp
            if self.zs_mode in ('fuse', 'fuse_gate'):
                lc, lz = lw.log_softmax(-1), torch.log(p_zs + 1e-8)
                if self.zs_fusew == 'entropy':
                    hc = -(lc.exp() * lc).sum(-1, keepdim=True); hz = -(p_zs * lz).sum(-1, keepdim=True)
                    a = hc / (hc + hz + 1e-8)
                elif self.zs_fusew == 'reliab':
                    ag = (lw.argmax(-1) == p_zs.argmax(-1)).float().mean().item()
                    self.rel_agree = ag if self.rel_agree is None else 0.99 * self.rel_agree + 0.01 * ag
                    if self.rel_at is not None:
                        C = lw.shape[1]; at = min(max(self.rel_at, 0.02), 0.98); ch = (1 - at) / (C - 1)
                        as_ = min(max((self.rel_agree - ch) / max(at - ch, 1e-3), 0.02), 0.98)
                        wt, ws = np.log(at * (C - 1) / (1 - at)), np.log(as_ * (C - 1) / (1 - as_))
                        self.rel_a = float(wt / (wt + ws))
                        self.rel_as = as_
                    a = self.rel_a
                else:
                    a = self.fuse_alpha()
                logits_pl = (1 - a) * lc + a * lz
                if self.zs_student_head:
                    fs = F.normalize(feats_x_ulb_w.detach().float() @ self.zs_P, dim=-1)
                    logits_pl = logits_pl + self.zs_beta * (100.0 * fs @ self.zs_T.T).log_softmax(-1)
            else:
                logits_pl = lw
            mask = self.call_hook("masking", "MaskingHook", logits_x_ulb=logits_pl)
            pseudo_label = self.call_hook("gen_ulb_targets", "PseudoLabelingHook", logits=logits_pl,
                                          use_hard_label=self.use_hard_label, T=self.T)
            with torch.no_grad():
                pf = logits_pl.softmax(-1)
                self.conf_mem[idx_ulb], self.pl_mem[idx_ulb] = pf.max(-1)
            agree = (lw.argmax(-1) == p_zs.argmax(-1)).float()
            if self.zs_mode in ('gate', 'fuse_gate'):
                mask = mask * agree
            # ----------------------------------------

            unsup_loss = self.consistency_loss(logits_x_ulb_s, pseudo_label, 'ce', mask=mask)
            if mask.sum() > 0:
                ent_loss, _ = entropy_loss(mask, logits_x_ulb_s, self.p_model, self.label_hist)
            else:
                ent_loss = 0.0
            mb = mask.bool()
            vision_embeds = torch.cat([feats_x_lb, feats_x_ulb_w[mb], feats_x_ulb_s[mb]])
            bank = projected_text_embeds_bank
            if self.zs_anchor == 'frozen':
                vision_embeds = vision_embeds.float() @ self.zs_P
                bank = self.zs_T
            text_embeds = torch.cat([bank[y_lb], bank[pseudo_label[mb]], bank[pseudo_label[mb]]])
            labels = torch.cat([y_lb, pseudo_label[mb], pseudo_label[mb]])
            contrastive_loss = compute_contrastive_loss(vision_embeds=vision_embeds, text_embeds=text_embeds,
                                                        labels=labels, temperature=self.contras_tempeture,
                                                        use_class_mask=self.use_class_maskoncontrastive)
            total_loss = sup_loss + self.lambda_u * unsup_loss + self.lambda_e * ent_loss + \
                self.lambda_c * contrastive_loss + ortho_loss * self.lambda_ortho

        with torch.no_grad():  # diagnostics only (true labels of unlabeled data never enter a loss)
            yt = self.ulb_targets[idx_ulb]
            ok = (pseudo_label == yt).float()
            diag = dict(zs_agree=agree.mean().item(), pl_acc=ok.mean().item(),
                        pl_acc_masked=((ok * mask).sum() / mask.sum().clamp(min=1)).item(),
                        clf_w_acc=(lw.argmax(-1) == yt).float().mean().item())
            # window counters over every sample (logging only, no RNG): who is right when the views disagree
            sc, tc = lw.argmax(-1), p_zs.argmax(-1)
            so, to, fo = (sc == yt), (tc == yt), (pseudo_label == yt) if pseudo_label.dim() == 1 else (pseudo_label.argmax(-1) == yt)
            dis = sc != tc
            bw = (~so) & (~to)
            st = getattr(self, '_dg', None)
            if st is None:
                st = self._dg = dict.fromkeys(['n', 's', 't', 'f', 'dis', 'dis_s', 'dis_t', 'dis_f_t', 'dis_f_s', 'bw', 'bw_same'], 0)
            for k, v in (('n', yt.numel()), ('s', so.sum()), ('t', to.sum()), ('f', fo.sum()), ('dis', dis.sum()),
                         ('dis_s', (dis & so).sum()), ('dis_t', (dis & to).sum()),
                         ('dis_f_t', (dis & (pseudo_label == tc if pseudo_label.dim() == 1 else pseudo_label.argmax(-1) == tc)).sum()),
                         ('dis_f_s', (dis & (pseudo_label == sc if pseudo_label.dim() == 1 else pseudo_label.argmax(-1) == sc)).sum()),
                         ('bw', bw.sum()), ('bw_same', (bw & (sc == tc)).sum())):
                st[k] += int(v)
            if (self.it + 1) % 1024 == 0:
                n = max(1, st['n']); d = max(1, st['dis']); b = max(1, st['bw'])
                self.print_fn(f"dgwin @{self.it + 1}: n {st['n']} student {st['s']/n:.4f} teacher {st['t']/n:.4f} "
                              f"fused {st['f']/n:.4f} disagree {st['dis']/n:.4f} | on disagree: student_right {st['dis_s']/d:.4f} "
                              f"teacher_right {st['dis_t']/d:.4f} fused_takes_teacher {st['dis_f_t']/d:.4f} "
                              f"fused_takes_student {st['dis_f_s']/d:.4f} | both_wrong {st['bw']/n:.4f} same_wrong {st['bw_same']/b:.4f}")
                self._dg = None
        if self.zs_dump_at and self.it + 1 == self.num_train_iter and self.num_train_iter in self.zs_dump_at:
            self.dump_state(self.num_train_iter)
        out_dict = self.process_out_dict(loss=total_loss, feat=feat_dict)
        log_dict = self.process_log_dict(sup_loss=sup_loss.item(), unsup_loss=unsup_loss.item(),
                                         contrastive_loss=contrastive_loss.item(), ortho_loss=ortho_loss.item(),
                                         total_loss=total_loss.item(), util_ratio=mask.float().mean().item(), **diag)
        return out_dict, log_dict

    @staticmethod
    def get_argument():
        return TextMatch.get_argument() + [
            SSL_Argument('--zs_mode', str, 'fuse'),
            SSL_Argument('--zs_alpha', float, 0.5),
            SSL_Argument('--zs_weights', str, os.path.join(FGSSL_WEIGHTS, 'openai_clip_vit_b16_openclip.pt')),
            SSL_Argument('--zs_prompt', str, 'a photo of a {}, a type of bird.'),
            SSL_Argument('--zs_anchor', str, 'learned'),
            SSL_Argument('--zs_refine_every', int, 0),
            SSL_Argument('--zs_prompts', str, 'single'),
            SSL_Argument('--zs_views', str, 'centre'),
            SSL_Argument('--zs_fusew', str, 'fixed'),
            SSL_Argument('--zs_student_head', int, 0),
            SSL_Argument('--zs_beta', float, 0.5),
            SSL_Argument('--zs_lp_alpha', float, 0.0),
            SSL_Argument('--zs_lp_k', int, 10),
            SSL_Argument('--zs_lp_seeds', int, 0),
            SSL_Argument('--zs_balance', int, 0),
            SSL_Argument('--zs_lp_calib', int, 0),
            SSL_Argument('--zs_teacher', str, 'proto'),
            SSL_Argument('--zs_dproto', int, 1),
            SSL_Argument('--zs_space', str, 'clip'),
            SSL_Argument('--zs_foreign', str, 'dinov2_b'),
            SSL_Argument('--zs_filter', str, 'median'),
            SSL_Argument('--zs_lb_in_proto', int, 1),
            SSL_Argument('--zs_calib', str, 'match'),
            SSL_Argument('--zs_refine_stop', int, 0),
            SSL_Argument('--zs_knn', int, 0),
            SSL_Argument('--zs_birth', str, 'clip'),
            SSL_Argument('--zs_refine_space', str, 'clip'),
            SSL_Argument('--zs_alpha_sched', str, 'fixed'),
            SSL_Argument('--zs_dump_at', str, ''),
            SSL_Argument('--zs_dump_dir', str, ''),
        ]
