"""ZSMatch: SemiVisBooster (TextMatch) + a FROZEN zero-shot vision-language view for pseudo labels.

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
from semilearn.algorithms.utils import SSL_Argument
from .text_match import TextMatch, entropy_loss, compute_contrastive_loss, orthogonal_regularization

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


@torch.no_grad()
def zero_shot_probs(paths, class_names, weights, prompt, img_size=224, crop_ratio=0.875, bs=128):
    import open_clip
    sd = torch.load(weights, map_location='cpu', weights_only=False)
    sd = sd['state_dict'] if isinstance(sd, dict) and 'state_dict' in sd else sd
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
    m = open_clip.create_model('ViT-B-16', pretrained=None, force_quick_gelu=True)
    m.load_state_dict(sd, strict=True)
    m = m.cuda().eval()
    tok = open_clip.get_tokenizer('ViT-B-16')
    T = F.normalize(m.encode_text(tok([prompt.format(c) for c in class_names]).cuda()).float(), dim=-1)
    tf = transforms.Compose([transforms.Resize(int(img_size / crop_ratio)), transforms.CenterCrop(img_size),
                             transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    out, emb = [], []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + bs]]).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            f = m.encode_image(x)
        f = F.normalize(f.float(), dim=-1)
        out.append((100.0 * f @ T.T).softmax(-1).cpu()); emb.append(f.cpu())
    P = sd['visual.proj'].float().clone()
    del m
    torch.cuda.empty_cache()
    return torch.cat(out), torch.cat(emb), T.cpu(), P


@ALGORITHMS.register('zsmatch2')
class ZSMatch2(TextMatch):
    def __init__(self, args, net_builder, tb_log=None, logger=None):
        super().__init__(args, net_builder, tb_log, logger)
        assert not self.apply_mixup, 'zsmatch keeps the TextMatch default apply_mixup=False'
        self.zs_mode, self.zs_alpha = args.zs_mode, float(args.zs_alpha)
        assert self.zs_mode in ('fuse', 'gate', 'fuse_gate')
        from semilearn.datasets import cub_class_names
        cn = cub_class_names(os.path.join(args.data_dir, 'CUB_200_2011'))
        ulb = self.dataset_dict['train_ulb']
        zp, emb, T, P = zero_shot_probs(list(ulb.data), [cn[k] for k in sorted(cn)], args.zs_weights, args.zs_prompt,
                                        args.img_size, args.crop_ratio)
        self.zs_p, self.zs_emb, self.zs_T, self.zs_P = (t.cuda(self.gpu) for t in (zp, emb, T, P))
        self.zs_anchor, self.zs_refine_every = args.zs_anchor, int(args.zs_refine_every)
        assert self.zs_anchor in ('learned', 'frozen')
        n = len(ulb.data)
        self.pl_mem = torch.full((n,), -1, dtype=torch.long, device=self.zs_p.device)
        self.conf_mem = torch.zeros(n, device=self.zs_p.device)
        self.ulb_targets = torch.as_tensor(np.asarray(ulb.targets), dtype=torch.long).cuda(self.gpu)
        zacc = (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()
        self.print_fn('zsmatch: mode=%s alpha=%.2f zero-shot view on %d unlabeled images, acc %.4f (logging only)'
                      % (self.zs_mode, self.zs_alpha, len(ulb.data), zacc))

    @torch.no_grad()
    def refine_teacher(self):
        C = self.zs_T.shape[0]
        W = self.zs_T.clone(); used = 0
        for c in range(C):
            sel = self.pl_mem == c
            if sel.sum() == 0:
                continue
            cf = self.conf_mem[sel]
            keep = sel.nonzero().squeeze(1)[cf >= cf.median()]
            W[c] = F.normalize(F.normalize(self.zs_T[c], dim=0) + F.normalize(self.zs_emb[keep].mean(0), dim=0), dim=0)
            used += 1
        self.zs_p = (100.0 * self.zs_emb @ W.T).softmax(-1)
        acc = (self.zs_p.argmax(1) == self.ulb_targets).float().mean().item()
        self.print_fn('zsmatch refine @%d: %d/%d classes updated, teacher acc %.4f (logging only)' % (self.it, used, C, acc))

    def train_step(self, x_lb, y_lb, idx_ulb, x_ulb_w, x_ulb_s):
        if self.zs_refine_every > 0 and self.it > 0 and self.it % self.zs_refine_every == 0:
            self.refine_teacher()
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
            if self.zs_mode in ('fuse', 'fuse_gate'):
                logits_pl = (1 - self.zs_alpha) * lw.log_softmax(-1) + self.zs_alpha * torch.log(p_zs + 1e-8)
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
            SSL_Argument('--zs_weights', str, os.path.join(os.environ.get('FGSSL_WEIGHTS', 'weights'), 'openai_clip_vit_b16_openclip.pt')),
            SSL_Argument('--zs_prompt', str, 'a photo of a {}, a type of bird.'),
            SSL_Argument('--zs_anchor', str, 'learned'),
            SSL_Argument('--zs_refine_every', int, 0),
        ]
