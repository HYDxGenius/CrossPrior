# bench: CUB-200-2011 for USB. Mirrors food101.py (same transforms); optional validation hold-out from TRAIN.
import os
import math
import numpy as np
from PIL import Image
from torchvision import transforms
from .datasetbase import BasicDataset
from semilearn.datasets.augmentation import RandAugment, RandomResizedCropAndInterpolation
from semilearn.datasets.utils import split_ssl_data

NORM = {'imagenet': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        'clip': ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))}


def _read(root):
    names = [l.split()[1] for l in open(os.path.join(root, 'images.txt'))]
    labels = [int(l.split()[1]) - 1 for l in open(os.path.join(root, 'image_class_labels.txt'))]
    is_train = [int(l.split()[1]) for l in open(os.path.join(root, 'train_test_split.txt'))]
    paths = [os.path.join(root, 'images', n) for n in names]
    tr = [(p, y) for p, y, t in zip(paths, labels, is_train) if t]
    te = [(p, y) for p, y, t in zip(paths, labels, is_train) if not t]
    return [p for p, _ in tr], [y for _, y in tr], [p for p, _ in te], [y for _, y in te]


def cub_class_names(root):
    return {int(l.split()[0]) - 1: l.split()[1].split('.', 1)[1].replace('_', ' ') for l in open(os.path.join(root, 'classes.txt'))}


def get_cub(args, alg, name, num_labels, num_classes, data_dir='./data', include_lb_to_ulb=True):
    root = os.path.join(data_dir, 'CUB_200_2011')
    data, targets, test_data, test_targets = _read(root)

    eval_split = getattr(args, 'eval_split', 'test')
    if eval_split == 'val':
        per_class = int(getattr(args, 'val_per_class', 5))
        rng = np.random.RandomState(0)          # fixed: independent of the run seed
        t = np.asarray(targets)
        val_idx = np.concatenate([rng.choice(np.where(t == c)[0], per_class, replace=False) for c in range(num_classes)])
        keep = np.setdiff1d(np.arange(len(t)), val_idx)
        test_data, test_targets = [data[i] for i in val_idx], [targets[i] for i in val_idx]
        data, targets = [data[i] for i in keep], [targets[i] for i in keep]
        print(f"bench: held out {len(val_idx)} train images as validation; {len(data)} remain for lb/ulb")

    mean, std = NORM[getattr(args, 'norm_stats', 'imagenet')]
    img_size = args.img_size
    crop_ratio = args.crop_ratio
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

    lb_data, lb_targets, ulb_data, ulb_targets = split_ssl_data(args, data, targets, num_classes,
                                                                lb_num_labels=num_labels,
                                                                ulb_num_labels=args.ulb_num_labels,
                                                                lb_imbalance_ratio=args.lb_imb_ratio,
                                                                ulb_imbalance_ratio=args.ulb_imb_ratio,
                                                                include_lb_to_ulb=include_lb_to_ulb)
    if alg == 'fullysupervised':
        lb_data, lb_targets = data, targets
    print(f"bench: cub lb={len(lb_data)} ulb={len(ulb_data)} eval={len(test_data)} ({eval_split})")

    lb_dset = CUBDataset(alg, lb_data, lb_targets, num_classes, transform_weak, False, transform_strong, False)
    ulb_dset = CUBDataset(alg, ulb_data, ulb_targets, num_classes, transform_weak, True, transform_strong, False)
    eval_dset = CUBDataset(alg, test_data, test_targets, num_classes, transform_val, False, None, False)
    return lb_dset, ulb_dset, eval_dset


class CUBDataset(BasicDataset):
    def __sample__(self, idx):
        img = Image.open(self.data[idx]).convert("RGB")
        return img, self.targets[idx]
