# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from semilearn.datasets.utils import split_ssl_data, get_collactor
from semilearn.datasets.cv_datasets import get_cifar, get_eurosat, get_imagenet, get_medmnist, get_semi_aves, get_stl10, get_svhn, get_food101
from semilearn.datasets.cv_datasets import get_flowers102
from semilearn.datasets.cv_datasets import cifar100_label_name, cifar100_label_text, food101_label_name, food101_label_text, flowers102_label_name
from semilearn.datasets.cv_datasets import tissuemnist_label_text, tissuemnist_label_name
from semilearn.datasets.cv_datasets import stl10_label_text, stl10_label_name
from semilearn.datasets.cv_datasets import semi_aves_label_name, semi_aves_label_text
from semilearn.datasets.cv_datasets import eurosat_label_name, eurosat_label_text
from semilearn.datasets.nlp_datasets import get_json_dset
try:  # bench: torchaudio is absent in the datakom container; audio datasets are never used here
    from semilearn.datasets.audio_datasets import get_pkl_dset
except ImportError:
    get_pkl_dset = None
from semilearn.datasets.samplers import name2sampler, DistributedSampler, WeightedDistributedSampler, ImageNetDistributedSampler

from semilearn.datasets.cv_datasets import get_cub, cub_class_names
from semilearn.datasets.cv_datasets.fgvc_generic import get_fgvc, fg_class_names, FG_DATASETS


def class_names_for(args):
    import os as _os
    if args.dataset == 'cub':
        return cub_class_names(_os.path.join(args.data_dir, 'CUB_200_2011'))
    return fg_class_names(args.data_dir, args.dataset)
