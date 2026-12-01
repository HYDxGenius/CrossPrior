"""Build <D>/fgssl_index/<name>/{img_root.txt, classes.txt, train.txt, test.txt} (Semi-Aves: l_train, u_train_in, val,
test) for the generic loader (semilearn/datasets/cv_datasets/fgvc_generic.py). Run on hefest (needs /data).
usage: python prep_fgvc_index.py <D=/data/datasets/$USER/fgssl> <semiaves_classes.txt> [names...]"""
import os, sys, glob
D = sys.argv[1]; SAC = sys.argv[2]; R = os.path.dirname(D)
names = sys.argv[3:] or ['aircraft', 'cars', 'nabirds', 'food101', 'semiaves']


def write(name, img_root, classes, splits):
    o = os.path.join(D, 'fgssl_index', name); os.makedirs(o, exist_ok=True)
    open(f'{o}/img_root.txt', 'w').write(img_root + '\n')
    open(f'{o}/classes.txt', 'w').write(''.join(f'{i}\t{c}\n' for i, c in enumerate(classes)))
    ir = img_root if os.path.isabs(img_root) else os.path.join(D, img_root)
    for s, rows in splits.items():
        ys = sorted({y for _, y in rows})
        missing = [p for p, _ in rows[:50] if not os.path.isfile(os.path.join(ir, p))]
        assert not missing, (name, s, missing[:3])
        open(f'{o}/{s}.txt', 'w').write(''.join(f'{p}\t{y}\n' for p, y in rows))
        print(f'{name:9s} {s:11s} n={len(rows):6d} classes={len(ys)} range={ys[0]}..{ys[-1]}')
    print(f'{name}: {len(classes)} class names, img_root={img_root}')


for n in names:
    if n == 'aircraft':
        b = f'{R}/fgvc-aircraft-2013b/data'
        cls = [l.strip() for l in open(f'{b}/variants.txt') if l.strip()]; ci = {c: i for i, c in enumerate(cls)}
        rd = lambda f: [(l.split(' ', 1)[0] + '.jpg', ci[l.strip().split(' ', 1)[1]]) for l in open(f'{b}/{f}') if l.strip()]
        write(n, '../fgvc-aircraft-2013b/data/images', cls,
              {'train': rd('images_variant_trainval.txt'), 'test': rd('images_variant_test.txt')})
    elif n == 'cars':
        b = f'{R}/stanford_cars'
        cls = [l.rstrip('\n').split('\t', 1)[1] for l in open(f'{b}/classes.txt')]
        rd = lambda f: [(a, int(y)) for a, y in (l.rstrip('\n').split('\t') for l in open(f'{b}/{f}'))]
        write(n, '../stanford_cars', cls, {'train': rd('train_list.txt'), 'test': rd('test_list.txt')})
    elif n == 'nabirds':
        b = f'{R}/nabirds'
        img = dict(l.split() for l in open(f'{b}/images.txt'))
        lab = dict(l.split() for l in open(f'{b}/image_class_labels.txt'))
        tr = dict(l.split() for l in open(f'{b}/train_test_split.txt'))
        cname = dict(l.rstrip('\n').split(' ', 1) for l in open(f'{b}/classes.txt'))
        used = sorted({lab[k] for k in img}, key=int); ci = {c: i for i, c in enumerate(used)}
        rows = {'train': [], 'test': []}
        for k in sorted(img):
            rows['train' if tr[k] == '1' else 'test'].append((img[k], ci[lab[k]]))
        write(n, '../nabirds/images', [cname[c] for c in used], rows)
    elif n == 'food101':
        b = f'{R}/food-101'
        cls = [l.strip() for l in open(f'{b}/meta/classes.txt') if l.strip()]; ci = {c: i for i, c in enumerate(cls)}
        nice = [l.strip() for l in open(f'{b}/meta/labels.txt') if l.strip()]
        rd = lambda f: [(l.strip() + '.jpg', ci[l.split('/')[0]]) for l in open(f'{b}/meta/{f}') if l.strip()]
        write(n, '../food-101/images', nice, {'train': rd('train.txt'), 'test': rd('test.txt')})
    elif n == 'semiaves':
        b = f'{R}/semi-aves'
        cls = [l.rstrip('\n').split('\t', 1)[1] for l in open(SAC)]
        rd = lambda f: [(p, int(y)) for p, y in (l.split() for l in open(f'{b}/splits/{f}') if l.strip())]
        write(n, '../semi-aves', cls, {'l_train': rd('l_train.txt'), 'u_train_in': rd('u_train_in_oracle.txt'),
                                       'val': rd('val.txt'), 'test': rd('test.txt')})
