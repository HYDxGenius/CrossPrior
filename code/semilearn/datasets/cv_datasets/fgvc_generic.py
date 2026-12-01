# bench: generic fine-grained loader (Stanford Cars, FGVC-Aircraft, NABirds, Food-101, Semi-Aves) for USB.
# Same transforms and validation protocol as cub.py: eval_split='val' holds out `val_per_class` images per class from
# TRAIN with a fixed RandomState(0) (independent of the run seed); eval_split='test' evaluates the official test split.
# Semi-Aves keeps its official protocol: labelled = l_train, unlabelled = u_train_in, val = official val.
#
# Index layout (built by tools/prep_fgvc_index.py), <data_dir>/fgssl_index/<name>/:
#   img_root.txt   one line: image root, relative to <data_dir> (or absolute)
#   classes.txt    "<idx>\t<class name>" per line, idx = 0..C-1
#   train.txt / test.txt (Semi-Aves: l_train.txt, u_train_in.txt, val.txt, test.txt)   "<relpath>\t<label>"
import os
import math
import numpy as np
from PIL import Image
from torchvision import transforms
from .datasetbase import BasicDataset
from .cub import NORM
from semilearn.datasets.augmentation import RandAugment, RandomResizedCropAndInterpolation
from semilearn.datasets.utils import split_ssl_data

FG_DATASETS = {'fg_cars': 'cars', 'fg_aircraft': 'aircraft', 'fg_nabirds': 'nabirds', 'fg_food': 'food101',
               'fg_semiaves': 'semiaves'}


def _root(data_dir, name):
    return os.path.join(data_dir, 'fgssl_index', FG_DATASETS[name])


def _img_root(data_dir, name):
    r = open(os.path.join(_root(data_dir, name), 'img_root.txt')).read().strip()
    return r if os.path.isabs(r) else os.path.join(data_dir, r)


def _read(data_dir, name, split):
    ir = _img_root(data_dir, name)
    p, y = [], []
    for line in open(os.path.join(_root(data_dir, name), split + '.txt')):
        a, b = line.rstrip('\n').split('\t')
        p.append(os.path.join(ir, a)); y.append(int(b))
    return p, y


def fg_class_names(data_dir, name):
    out = {}
    for line in open(os.path.join(_root(data_dir, name), 'classes.txt')):
        a, b = line.rstrip('\n').split('\t', 1)
        out[int(a)] = b
    return out


def get_fgvc(args, alg, name, num_labels, num_classes, data_dir='./data', include_lb_to_ulb=True):
    eval_split = getattr(args, 'eval_split', 'test')
    mean, std = NORM[getattr(args, 'norm_stats', 'imagenet')]
    img_size, crop_ratio = args.img_size, args.crop_ratio
    transform_weak = transforms.Compose([
        transforms.Resize((int(math.floor(img_size / crop_ratio)), int(math.floor(img_size / crop_ratio)))),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    transform_strong = transforms.Compose([
        transforms.Resize(int(math.floor(img_size / crop_ratio))),
        RandomResizedCropAndInterpolation((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        RandAugment(3, 10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    transform_val = transforms.Compose([
        transforms.Resize(math.floor(int(img_size / crop_ratio))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    if name == 'fg_semiaves':   # official protocol, num_labels ignored
        lb_data, lb_targets = _read(data_dir, name, 'l_train')
        ulb_data, ulb_targets = _read(data_dir, name, 'u_train_in')   # u_in labels: *_oracle, logging only
        if include_lb_to_ulb:
            ulb_data, ulb_targets = lb_data + ulb_data, lb_targets + ulb_targets
        test_data, test_targets = _read(data_dir, name, 'val' if eval_split == 'val' else 'test')
    else:
        data, targets = _read(data_dir, name, 'train')
        test_data, test_targets = _read(data_dir, name, 'test')
        if eval_split == 'val':
            per_class = int(getattr(args, 'val_per_class', 5))
            rng = np.random.RandomState(0)          # fixed: independent of the run seed
            t = np.asarray(targets)
            val_idx = np.concatenate([rng.choice(np.where(t == c)[0], per_class, replace=False) for c in range(num_classes)])
            keep = np.setdiff1d(np.arange(len(t)), val_idx)
            test_data, test_targets = [data[i] for i in val_idx], [targets[i] for i in val_idx]
            data, targets = [data[i] for i in keep], [targets[i] for i in keep]
            print(f"bench: held out {len(val_idx)} train images as validation; {len(data)} remain for lb/ulb")
        lb_data, lb_targets, ulb_data, ulb_targets = split_ssl_data(args, data, targets, num_classes,
                                                                    lb_num_labels=num_labels,
                                                                    ulb_num_labels=args.ulb_num_labels,
                                                                    lb_imbalance_ratio=args.lb_imb_ratio,
                                                                    ulb_imbalance_ratio=args.ulb_imb_ratio,
                                                                    include_lb_to_ulb=include_lb_to_ulb)
    if alg == 'fullysupervised':
        lb_data, lb_targets = ulb_data, ulb_targets
    print(f"bench: {name} lb={len(lb_data)} ulb={len(ulb_data)} eval={len(test_data)} ({eval_split})")
    lb_dset = FGDataset(alg, list(lb_data), list(lb_targets), num_classes, transform_weak, False, transform_strong, False)
    ulb_dset = FGDataset(alg, list(ulb_data), list(ulb_targets), num_classes, transform_weak, True, transform_strong, False)
    eval_dset = FGDataset(alg, test_data, test_targets, num_classes, transform_val, False, None, False)
    return lb_dset, ulb_dset, eval_dset


class FGDataset(BasicDataset):
    def __sample__(self, idx):
        img = Image.open(self.data[idx]).convert("RGB")
        return img, self.targets[idx]
