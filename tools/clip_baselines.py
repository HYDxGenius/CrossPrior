"""CLIP-only reference rows on the exact splits of the SSL runs (run tools/export_splits.py first):
  clipzs_<setting>_s0  zero-shot with the frozen CLIP teacher (open_clip ViT-B/16, OpenAI weights) and the same prompt as
                       the CrossPrior config of that setting; no training
  clipLP_<setting>_s0  linear probe (CLIP paper protocol): L2-normalised image features of the labelled images,
                       sklearn LogisticRegression (lbfgs), C swept over 10^-6..10^6 and chosen on VALIDATION
Writes logs/<name>.out (FINAL_METRICS with validation accuracy, as train.py does) and
code/saved_models/cub_ssl_bench/<name>/SEALED_test.json (test accuracy, never printed).
usage: python tools/clip_baselines.py [--settings cub_200,...] [--methods zs,lp]"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F, yaml
from PIL import Image
from torchvision import transforms

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--settings', default='cub_200,cub_400,cub_1000,cars_196,cars_392,cars_980,aircraft_100,aircraft_200,'
                                      'aircraft_500,food_101,food_202,food_505,semiaves_3959')
ap.add_argument('--methods', default='zs,lp')
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
a = ap.parse_args()
sys.path.insert(0, os.path.join(REPO, 'code'))
import open_clip  # noqa: E402

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
m = open_clip.create_model('ViT-B-16', pretrained=None, force_quick_gelu=True)
m.load_state_dict(torch.load(os.path.join(a.weights, 'openai_clip_vit_b16_openclip.pt'), map_location='cpu',
                             weights_only=False), strict=True)
m = m.cuda().eval(); tok = open_clip.get_tokenizer('ViT-B-16')
tf = transforms.Compose([transforms.Resize(int(224 / 0.875)), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize(MEAN, STD)])


def read(p):
    r = [l.rstrip('\n').split('\t') for l in open(p)]
    return [x for x, _ in r], np.array([int(y) for _, y in r])


@torch.no_grad()
def feats(paths, bs=256):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(q).convert('RGB')) for q in paths[i:i + bs]]).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(F.normalize(m.encode_image(x).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def finish(name, val_acc, test_acc, n_test, extra):
    os.makedirs(os.path.join(REPO, 'logs'), exist_ok=True)
    d = os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench', name); os.makedirs(d, exist_ok=True)
    with open(os.open(os.path.join(d, 'SEALED_test.json'), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'top1': float(test_acc), 'n': int(n_test), **extra}, f)
    line = 'FINAL_METRICS ' + json.dumps({'acc_last': round(100 * val_acc, 2), 'acc_best': round(100 * val_acc, 2),
                                          'best_it': 0, 'it': 0, 'eval_split': 'val', 'seed': 0, **extra})
    open(os.path.join(REPO, 'logs', name + '.out'), 'w').write(line + '\nSEALED_TEST written; not printed\n')
    print(name, line)


for s in a.settings.split(','):
    sp = os.path.join(REPO, 'splits', f'{s}_s0')
    cfg = yaml.safe_load(open(os.path.join(REPO, 'configs', f'zs3dino_last_{s}_s0.yaml')))
    prompt = cfg.get('zs_prompt', 'a photo of a {}, a type of bird.')
    sys.argv = ['x']
    from semilearn.datasets import class_names_for
    import types
    cn = class_names_for(types.SimpleNamespace(dataset=cfg['dataset'], data_dir=os.environ.get(
        'FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl'))))
    names = [cn[k] for k in sorted(cn)]
    (lp_, ly), (vp, vy), (tp, ty) = read(f'{sp}/lb.txt'), read(f'{sp}/val.txt'), read(f'{sp}/test_SEALED.txt')
    Fv, Ft = feats(vp), feats(tp)
    if 'zs' in a.methods.split(','):
        with torch.no_grad():
            T = F.normalize(m.encode_text(tok([prompt.format(c) for c in names]).cuda()).float(), dim=-1).cpu().numpy()
        finish(f'clipzs_{s}_s0', ((Fv @ T.T).argmax(1) == vy).mean(), ((Ft @ T.T).argmax(1) == ty).mean(), len(ty),
               {'prompt': prompt})
    if 'lp' in a.methods.split(','):
        from sklearn.linear_model import LogisticRegression
        Fl = feats(lp_)
        best = (-1, None)
        for C in 10.0 ** np.arange(-6, 7):
            clf = LogisticRegression(C=C, max_iter=1000).fit(Fl, ly)
            acc = (clf.predict(Fv) == vy).mean()
            if acc > best[0]:
                best = (acc, C, clf)
        acc, C, clf = best
        finish(f'clipLP_{s}_s0', acc, (clf.predict(Ft) == ty).mean(), len(ty), {'C': float(C)})
