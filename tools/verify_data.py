"""Check that the downloaded data matches the shipped split index exactly (every file exists, counts match, Cars labels
agree line by line with the regenerated list). Exit code 1 on any mismatch.
usage: python tools/verify_data.py [data_dir=<repo>/data/fgssl]"""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'data', 'fgssl')
EXPECT = {  # split -> number of images (official splits; val is carved out of train at run time, 5 per class)
    'cars': {'train': 8144, 'test': 8041}, 'aircraft': {'train': 6667, 'test': 3333},
    'food101': {'train': 75750, 'test': 25250},
    'semiaves': {'l_train': 3959, 'u_train_in': 26640, 'val': 2000, 'test': 8000},
}
ok = True
for name, splits in EXPECT.items():
    o = os.path.join(D, 'fgssl_index', name)
    r = open(os.path.join(o, 'img_root.txt')).read().strip()
    ir = r if os.path.isabs(r) else os.path.join(D, r)
    for s, n in splits.items():
        rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(o, s + '.txt'))]
        miss = [p for p, _ in rows if not os.path.isfile(os.path.join(ir, p))]
        good = len(rows) == n and not miss
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name:9s} {s:11s} index={len(rows):6d} expected={n:6d} missing={len(miss)}"
              + (f" e.g. {miss[0]}" if miss else ''))
    if name == 'cars':
        for s in ('train', 'test'):
            a = [l.rstrip('\n') for l in open(os.path.join(o, s + '.txt'))]
            b = [l.rstrip('\n') for l in open(os.path.join(ir, s + '_list.txt'))]
            same = a == b
            ok &= same
            print(f"{'OK ' if same else 'BAD'} cars      {s} list identical to index (path+label order): {same}")
cub = os.path.join(D, 'CUB_200_2011')
n = sum(1 for _ in open(os.path.join(cub, 'images.txt')))
miss = sum(not os.path.isfile(os.path.join(cub, 'images', l.split()[1])) for l in open(os.path.join(cub, 'images.txt')))
ok &= n == 11788 and miss == 0
print(f"{'OK ' if n == 11788 and not miss else 'BAD'} cub       images={n} expected=11788 missing={miss}")
print('ALL OK' if ok else 'MISMATCH: fix the layout before training')
sys.exit(0 if ok else 1)
