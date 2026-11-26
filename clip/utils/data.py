import os
import os.path as osp
import numpy as np
from torchvision import datasets, transforms
from torchvision.transforms.functional import InterpolationMode
from utils.toolkit import split_images_labels, get_dataset_class_names
from utils.imagenet_r_classes import imagenet_r_class_names
from clip_backbones.clip import clip
from PIL import Image
from torch.utils.data import Dataset
import json
import yaml
import warnings


base_dir = '/raid/NFS_SHARE/datasets/'


def check_isfile(fpath):
    """Check if the given path is a file.

    Args:
        fpath (str): file path.

    Returns:
       bool
    """
    isfile = osp.isfile(fpath)
    if not isfile:
        warnings.warn('No file found at "{}"'.format(fpath))
    return isfile


class Datum:
    """Data instance which defines the basic attributes.

    Args:
        impath (str): image path.
        label (int): class label.
        domain (int): domain label.
        classname (str): class name.
    """

    def __init__(self, impath="", label=0, domain=0, classname=""):
        assert isinstance(impath, str)
        assert check_isfile(impath)

        self._impath = impath
        self._label = label
        self._domain = domain
        self._classname = classname

    @property
    def impath(self):
        return self._impath

    @property
    def label(self):
        return self._label

    @property
    def domain(self):
        return self._domain

    @property
    def classname(self):
        return self._classname


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)
    return param


def read_json(fpath):
    """Read json file from a path."""
    with open(fpath, "r") as f:
        obj = json.load(f)
    return obj


def read_split(filepath, path_prefix):
        def _convert(items):
            out = []
            for impath, label, classname in items:
                impath = os.path.join(path_prefix, impath)
                item = Datum(impath=impath, label=int(label), classname=classname)
                out.append(item)
            return out

        print(f"Reading split from {filepath}")
        split = read_json(filepath)
        train = _convert(split["train"])
        val = _convert(split["val"])
        test = _convert(split["test"])

        return train, val, test


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None


class iCIFAR10(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = []
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
        ),
    ]

    class_order = np.arange(10).tolist()

    def download_data(self):
        # train_dataset = datasets.cifar.CIFAR10("./data", train=True, download=True)
        # test_dataset = datasets.cifar.CIFAR10("./data", train=False, download=True)
        train_dataset = datasets.cifar.CIFAR10(os.path.join(base_dir, 'cifarpy'), train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10(os.path.join(base_dir, 'cifarpy'), train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.ToTensor()
    ]
    test_trsf = [transforms.ToTensor()]
    common_trsf = [
        transforms.Normalize(
            mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)
        ),
    ]

    class_order = np.arange(100).tolist()

    def download_data(self):
        try:
            train_dataset = datasets.cifar.CIFAR100(os.path.join(base_dir, 'cifarpy'), train=True, download=True)
            test_dataset = datasets.cifar.CIFAR100(os.path.join(base_dir, 'cifarpy'), train=False, download=True)
        except:
            data_path = os.path.join(os.path.dirname(os.getcwd()), 'train_data')
            train_dataset = datasets.cifar.CIFAR100(data_path, train=True, download=True)  # for gadi
            test_dataset = datasets.cifar.CIFAR100(data_path, train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(train_dataset.targets)
        self.test_data, self.test_targets = test_dataset.data, np.array(test_dataset.targets)


def build_transform_coda_prompt(is_train, args):
    if is_train:        
        transform = [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.0,0.0,0.0), (1.0,1.0,1.0)),
        ]
        return transform

    t = []
    if args["dataset"].startswith("imagenet"):
        t = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.0,0.0,0.0), (1.0,1.0,1.0)),
        ]
    else:
        t = [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize((0.0,0.0,0.0), (1.0,1.0,1.0)),
        ]

    return t


def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3. / 4., 4. / 3.)
        
        transform = [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())
    
    # return transforms.Compose(t)
    return t


class iCIFAR224(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = False

        if 'vl' in args['model_name']:
            self.train_trsf = clip._transform(224, is_train=True)
            self.test_trsf = clip._transform(224, is_train=False)
        elif args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
        self.class_names = None

    def download_data(self):
        try:
            base_dir = '/raid/NFS_SHARE/datasets/'
            train_dataset = datasets.cifar.CIFAR100(os.path.join(base_dir, 'cifarpy'), train=True, download=True)
            test_dataset = datasets.cifar.CIFAR100(os.path.join(base_dir, 'cifarpy'), train=False, download=True)
        except:
            data_path = os.path.join(os.path.dirname(os.getcwd()), 'train_data')
            train_dataset = datasets.cifar.CIFAR100(data_path, train=True, download=True)
            test_dataset = datasets.cifar.CIFAR100(data_path, train=False, download=True)

        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )
        self.class_names = train_dataset.classes


class iImageNet1000(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "[DATA-PATH]/train/"
        test_dir = "[DATA-PATH]/val/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iImageNet100(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "[DATA-PATH]/train/"
        test_dir = "[DATA-PATH]/val/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iImageNetR(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(200).tolist()
        
        self.class_names = None

    def download_data(self):
        if self.args['gadi']:
            # base_dir = './data/'
            base_dir = os.path.dirname(os.getcwd())
        else:
            base_dir = '/raid/NFS_SHARE/datasets'

        # assert 0, "You should specify the folder of your dataset"
        # train_dir = "./data/imagenet-r/train/"
        # test_dir = "./data/imagenet-r/test/"
        train_dir = os.path.join(base_dir, 'imagenet-r/train')
        test_dir = os.path.join(base_dir, 'imagenet-r/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        # ImageFolder assigns labels from the folders present in each split separately.
        assert train_dset.classes == test_dset.classes, 'ImageNet-R train/test class folders differ'

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

        # self.class_names = get_dataset_class_names(base_dir, 'imagenet-r')
        # Was: list(load_json('utils/des_imagenetr.json').keys()) -> the first 200 of the 1000 ImageNet-1k
        # names, misaligned with ImageNet-R labels. Map each wnid folder to its ImageNet-1k name instead.
        self.class_names = imagenet_r_class_names(
            train_dset.classes, load_json('utils/des_imagenetr.json').keys())
        print(list(zip(train_dset.classes[:5], self.class_names[:5])), '...', len(self.class_names), 'classes')


class iImageNetA(iData):
    use_path = True
    
    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(200).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "./data/imagenet-a/train/"
        test_dir = "./data/imagenet-a/test/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

class CUB(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
            
        self.common_trsf = []
        self.class_order = np.arange(200).tolist()
        self.class_names = None

    def download_data(self):
        if self.args['gadi']:
            base_dir = os.path.dirname(os.getcwd())
        else:
            base_dir = '/raid/NFS_SHARE/datasets/cub_200_2011/CUB_200_2011'

        train_dset = CUB200Dataset(root_dir=base_dir, is_train=True, transform=self.train_trsf)
        test_dset = CUB200Dataset(root_dir=base_dir, is_train=False, transform=self.test_trsf)

        self.train_data = np.array(train_dset.data)
        self.train_targets = np.array(train_dset.targets)
        
        self.test_data = np.array(test_dset.data)
        self.test_targets = np.array(test_dset.targets)
        
        classes_file = os.path.join(base_dir, 'classes.txt')
        self.class_names = []
        with open(classes_file, 'r') as f:
            for line in f:
                parts = line.strip().split(' ')
                if len(parts) >= 2:
                    name = parts[1].replace('_', ' ')
                    self.class_names.append(name)
        
        print(f"CUB Loaded: {len(self.train_data)} train images, {len(self.test_data)} test images.")

# class CUB(iData):
#     def __init__(self, args):
#         super().__init__()

#         self.args = args
#         self.use_path = True

#         if args["model_name"] == "coda_prompt":
#             self.train_trsf = build_transform_coda_prompt(True, args)
#             self.test_trsf = build_transform_coda_prompt(False, args)
#         else:
#             self.train_trsf = build_transform(True, args)
#             self.test_trsf = build_transform(False, args)
#         self.common_trsf = [
#             # transforms.ToTensor(),
#         ]

#         self.class_order = np.arange(200).tolist()
        
#         self.class_names = None

#     def download_data(self):
#         if self.args['gadi']:
#             # base_dir = './data/'
#             base_dir = os.path.dirname(os.getcwd())
#         else:
#             base_dir = '/raid/NFS_SHARE/datasets/'
#         # train_dir = "./data/cub/train/"
#         # test_dir = "./data/cub/test/"
#         train_dir = os.path.join(base_dir, 'cub/train')
#         test_dir = os.path.join(base_dir, 'cub/test')

#         train_dset = datasets.ImageFolder(train_dir)
#         test_dset = datasets.ImageFolder(test_dir)

#         self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
#         self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
#         self.class_names = load_json('utils/labels.json')['cub']
#         print(self.class_names)

class CUB200Dataset(Dataset):
    def __init__(self, root_dir, is_train=True, transform=None):
        """
        Custom Dataset for CUB-200-2011 that reads from the original text files
        without requiring physical folder reorganization.
        """
        self.root_dir = root_dir
        self.is_train = is_train
        self.transform = transform
        
        self.images_dir = os.path.join(root_dir, 'images')
        images_file = os.path.join(root_dir, 'images.txt')
        split_file = os.path.join(root_dir, 'train_test_split.txt')
        labels_file = os.path.join(root_dir, 'image_class_labels.txt')
        
        self.img_paths = {}
        with open(images_file, 'r') as f:
            for line in f:
                img_id, path = line.strip().split()
                self.img_paths[img_id] = path
                
        self.img_labels = {}
        with open(labels_file, 'r') as f:
            for line in f:
                img_id, label = line.strip().split()
                self.img_labels[img_id] = int(label) - 1 
                
        self.data = []
        self.targets = []
        target_split = '1' if is_train else '0'
        
        with open(split_file, 'r') as f:
            for line in f:
                img_id, split = line.strip().split()
                if split == target_split:
                    full_path = os.path.join(self.images_dir, self.img_paths[img_id])
                    self.data.append(full_path)
                    self.targets.append(self.img_labels[img_id])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        target = self.targets[idx]
        
        img = Image.open(img_path).convert('RGB')
        
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target
        

class TinyIMN(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(200).tolist()
        
        self.class_names = None

    def download_data(self):
        if self.args['gadi']:
            base_dir = './data/'
        else:
            base_dir = '/raid/NFS_SHARE/datasets/'
        # train_dir = "./data/cub/train/"
        # test_dir = "./data/cub/test/"
        train_dir = os.path.join(base_dir, 'tiny-imagenet-200')
        test_dir = os.path.join(base_dir, 'tiny-imagenet-200')
        self.class_names = load_json('utils/labels.json')['tinyimagenet']
        print(self.class_names)
        
        wnids_file = "/raid/NFS_SHARE/datasets/tiny-imagenet-200/wnids.txt"
        with open(wnids_file, "r") as f:
            class_ids = sorted([line.strip() for line in f.readlines()])  # Sort WNIDs
        # print(f"Total classes: {len(class_ids)}")
        # print(f"Example sorted class IDs: {class_ids[:5]}")
        # Load WordNet ID to class name mapping
        words_file = "/raid/NFS_SHARE/datasets/tiny-imagenet-200/words.txt"
        wnid_to_classname = {}
        with open(words_file, "r") as f:
            for line in f.readlines():
                wnid, classname = line.strip().split("\t")
                wnid_to_classname[wnid] = classname
        # Get class names for Tiny ImageNet
        tiny_imagenet_classes = {wnid: wnid_to_classname[wnid] for wnid in class_ids}
        class_to_idx = {name: i for i, name in enumerate(tiny_imagenet_classes)}

        # train_dset = datasets.ImageFolder(train_dir)
        # test_dset = datasets.ImageFolder(test_dir)

        # self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        # self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        self.train_data = []
        self.train_targets = []
        for class_name in os.listdir(os.path.join(train_dir, "train")):
            class_path = os.path.join(train_dir, "train", class_name, "images")
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                self.train_data.append(img_path)
                self.train_targets.append(class_to_idx[class_name])
        self.train_data = np.array(self.train_data)
        self.train_targets = np.array(self.train_targets)
        
        self.test_data = []
        self.test_targets = []
        val_labels = {}
        with open(os.path.join(test_dir, "val", "val_annotations.txt"), "r") as f:
            for line in f.readlines():
                parts = line.split("\t")
                val_labels[parts[0]] = class_to_idx[parts[1]]

        val_images_path = os.path.join(test_dir, "val", "images")
        for img_name in os.listdir(val_images_path):
            img_path = os.path.join(val_images_path, img_name)
            if img_name in val_labels:
                self.test_data.append(img_path)
                self.test_targets.append(val_labels[img_name])
                
        self.test_data = np.array(self.test_data)
        self.test_targets = np.array(self.test_targets)


class DomainNet(iData):
    """DomainNet (Peng et al., ICCV 2019) class-incremental: 345 classes, each with its images of all six domains, from
    the official image lists <root>/<domain>_<split>.txt (lines '<domain>/<class>/<file> <label>'). The class names
    (CLIP's text prompts) are read from the lists' folders, so that they match the labels."""
    domain_names = ("clipart", "infograph", "painting", "quickdraw", "real", "sketch")

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = True
        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = []
        self.class_order = np.arange(345).tolist()
        self.class_names = None

    def _read(self, root, split):
        paths, labels, folders = [], [], {}
        for domain in self.domain_names:
            with open(os.path.join(root, '{}_{}.txt'.format(domain, split))) as fr:
                for line in fr:
                    if not line.strip():
                        continue
                    path, label = line.rsplit(None, 1)
                    label, folder = int(label), path.split('/')[-2]
                    if folders.setdefault(label, folder) != folder:
                        raise ValueError('DomainNet {} lists: label {} is {} and {}'.format(split, label, folders[label],
                                                                                         folder))
                    paths.append(os.path.join(root, path))
                    labels.append(label)
        return np.array(paths), np.array(labels), folders

    def download_data(self):
        root = os.path.join('./data/' if self.args.get('gadi') else '/raid/NFS_SHARE/datasets/', 'domainnet')
        self.train_data, self.train_targets, folders = self._read(root, 'train')
        self.test_data, self.test_targets, test_folders = self._read(root, 'test')
        if folders != test_folders or sorted(folders) != list(range(345)):
            raise ValueError('DomainNet: the train and test lists must have the same 345 classes, labels 0-344')
        self.class_names = [folders[i].replace('_', ' ') for i in range(345)]
        rng = np.random.RandomState(0)   # images missing on disk would stop the run hours in: check a sample now
        for data in (self.train_data, self.test_data):
            sample = data[rng.choice(len(data), min(200, len(data)), replace=False)]
            missing = [p for p in sample if not os.path.isfile(p)]
            if missing:
                raise FileNotFoundError('DomainNet: {} of {} sampled images missing, e.g. {}'.format(
                    len(missing), len(sample), missing[0]))
        from utils.class_names import domainnet_classnames
        table = [v.replace('_', ' ') for v in domainnet_classnames.values()]
        print('DomainNet: {} training and {} test images, 345 classes; class names from the image lists ({} differ '
              'from utils/class_names.py)'.format(len(self.train_data), len(self.test_data),
                                                  sum(a != b for a, b in zip(self.class_names, table))))


class UCF(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
        
        self.class_names = None

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        # train_dir = "./data/cub/train/"
        # test_dir = "./data/cub/test/"
        train_dir = os.path.join(base_dir, 'ucf101/train')
        test_dir = os.path.join(base_dir, 'ucf101/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        # self.class_names = load_json('utils/labels.json')['ucf101']
        self.class_names = list(train_dset.class_to_idx.keys())
        self.class_names = [self.class_names[i].replace('_', ' ') for i in range(len(self.class_names))]
        # print(self.class_names)
        # print(list(train_dset.class_to_idx.keys()))
        # assert self.class_names == list(train_dset.class_to_idx.keys())
        


class AirCraft(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
        
        self.class_names = None

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        if self.args['gadi']:
            base_dir = './data/'
        else:
            base_dir = '/raid/NFS_SHARE/datasets/'
        # train_dir = "./data/cub/train/"
        # test_dir = "./data/cub/test/"
        train_dir = os.path.join(base_dir, 'aircraft/train')
        test_dir = os.path.join(base_dir, 'aircraft/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        
        # print(train_dset.class_to_idx)
        # print(test_dset.class_to_idx)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        self.class_names = load_json('utils/labels.json')['aircraft']
        # self.class_names = list(train_dset.class_to_idx.keys())
        print(self.class_names)
        # assert train_dset.class_to_idx.keys() == self.class_names


class Cars(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
        
        self.class_names = None

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        # train_dir = "./data/cub/train/"
        # test_dir = "./data/cub/test/"
        if self.args['gadi']:
            base_dir = './data/'
        else:
            base_dir = '/raid/NFS_SHARE/datasets/'
        train_dir = os.path.join(base_dir, 'cars/train')
        test_dir = os.path.join(base_dir, 'cars/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        
        # print(train_dset.class_to_idx)
        # print(test_dset.class_to_idx)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        # self.class_names = load_json('utils/labels.json')['cars']
        print(list(train_dset.class_to_idx.keys()))
        self.class_names = list(train_dset.class_to_idx.keys())
        print(self.class_names)
        # assert train_dset.class_to_idx.keys() == self.class_names
        

# class ISIC(iData):
#     def __init__(self, args):
#         super().__init__()

#         self.args = args
#         self.use_path = False

#         if args["model_name"] == "coda_prompt":
#             self.train_trsf = build_transform_coda_prompt(True, args)
#             self.test_trsf = build_transform_coda_prompt(False, args)
#         else:
#             self.train_trsf = build_transform(True, args)
#             self.test_trsf = build_transform(False, args)
#         self.common_trsf = [
#             # transforms.ToTensor(),
#         ]
        
#         # SIZE = (224, 224)
#         # MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
#         # self.train_trsf = transforms.Compose([
#         #     transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
#         #     transforms.RandomCrop(SIZE[0]),
#         #     transforms.RandomHorizontalFlip(0.5),
#         #     transforms.ToTensor(),
#         #     transforms.Normalize(mean=MEAN, std=STD),
#         # ])

#         # self.test_trsf = transforms.Compose([
#         #     transforms.Resize(size=(256, 256), interpolation=InterpolationMode.BICUBIC),
#         #     transforms.CenterCrop(SIZE[0]),
#         #     transforms.ToTensor(),
#         #     transforms.Normalize(mean=MEAN, std=STD),
#         # ])


#         # self.class_order = np.arange(7).tolist()
#         self.class_order = np.arange(6).tolist()
        
#         # self.class_names = ['melanoma',
#         #                     'melanocytic nevus',
#         #                     'basal cell carcinoma',
#         #                     'actinic keratosis or intraepithelial carcinoma',
#         #                     'benign keratosis',
#         #                     'dermatofibroma',
#         #                     'vascular skin lesion']
#         self.class_names = ['melanoma',
#                             'basal cell carcinoma',
#                             'actinic keratosis or intraepithelial carcinoma',
#                             'benign keratosis',
#                             'dermatofibroma',
#                             'vascular skin lesion']
        
#     def download_data(self):
#         # assert 0, "You should specify the folder of your dataset"
#         # train_dir = "./data/cub/train/"
#         # test_dir = "./data/cub/test/"
#         from utils.isic_loader import Isic
        
#         if self.args['gadi']:
#             base_dir = './data'
#         else:
#             base_dir = '/data/Datasets'
            
#         base_dir = os.path.join(base_dir, 'isic')
            
#         train_data = Isic(
#             root=base_dir,
#             train=True,
#             # download=True,
#             download=False,
#             # transform=self.train_trsf
#         )
#         test_data = Isic(
#             root=base_dir,
#             train=False,
#             # download=True,
#             download=False,
#             # transform=self.test_trsf
#         )
        
#         self.train_data, self.train_targets = train_data.data, np.array(
#             train_data.targets
#         )
#         self.test_data, self.test_targets = test_data.data, np.array(
#             test_data.targets
#         )
        
#         # self.train_data = train_data.data
#         # self.train_targets = train_data.targets
#         # self.test_data = test_data.data
#         # self.test_targets = test_data.targets
#         print(self.class_names)
        

class Caltech101(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
        
        self.class_names = None

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        # train_dir = "./data/cub/train/"
        # test_dir = "./data/cub/test/"
        train_dir = os.path.join(base_dir, 'caltech-101/train')
        test_dir = os.path.join(base_dir, 'caltech-101/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        
        # print(train_dset.class_to_idx)
        # print(test_dset.class_to_idx)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        self.class_names = load_json('utils/labels.json')['caltech101']
        # self.class_names = list(train_dset.class_to_idx.keys())
        print(train_dset.class_to_idx.keys())
        print(self.class_names)
        # assert train_dset.class_to_idx.keys() == self.class_names


class Caltech101(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
        
        self.class_names = None

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        # train_dir = "./data/cub/train/"
        # test_dir = "./data/cub/test/"
        train_dir = os.path.join(base_dir, 'caltech-101/train')
        test_dir = os.path.join(base_dir, 'caltech-101/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        
        # print(train_dset.class_to_idx)
        # print(test_dset.class_to_idx)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        self.class_names = load_json('utils/labels.json')['caltech101']
        # self.class_names = list(train_dset.class_to_idx.keys())
        print(train_dset.class_to_idx.keys())
        print(self.class_names)
        # assert train_dset.class_to_idx.keys() == self.class_names


class ObjectNet(iData):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(200).tolist()
        
        self.class_names = None

    def download_data(self):
        train_dir = os.path.join(base_dir, 'objectnet/train')
        test_dir = os.path.join(base_dir, 'objectnet/test')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        self.class_names = list(train_dset.class_to_idx.keys())
        self.class_names = [self.class_names[i].replace('_', ' ') for i in range(len(self.class_names))]
        # self.class_names = list(train_dset.class_to_idx.keys())
        # print(train_dset.class_to_idx.keys())
        print(self.class_names)
        # assert train_dset.class_to_idx.keys() == self.class_names


class omnibenchmark(iData):
    use_path = True
    
    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(300).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "./data/omnibenchmark/train/"
        test_dir = "./data/omnibenchmark/test/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class vtab(iData):
    use_path = True
    
    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(50).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "./data/vtab-cil/vtab/train/"
        test_dir = "./data/vtab-cil/vtab/test/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        print(train_dset.class_to_idx)
        print(test_dset.class_to_idx)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
