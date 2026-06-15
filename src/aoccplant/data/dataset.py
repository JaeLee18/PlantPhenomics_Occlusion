"""Paired (complete, occluded) silhouette dataset for training the MCT.

Expects a synthetic dataset laid out as::

    <data_root>/
    ├── complete/{id}/train/*.png          # ground-truth full silhouettes
    └── partial/{id}_0/train/*.png         # occluded counterparts (same filenames)

Each sample ``id`` contributes one (complete, occluded) pair per view. Pairs are
discovered by listing ``complete/`` and matching, for each view PNG, the file of
the same name under ``partial/{id}_0/``.

Train/validation split is by integer id: samples with ``int(id) <= train_max_id``
are training, the rest are validation (default ``train_max_id=800``).

Masks are binarized at 0.5 with the convention **plant = 0, background = 1**.

Set the dataset location with the ``data_root`` argument or the
``AOCCPLANT_DATA_ROOT`` environment variable. The subdirectory/suffix names are
configurable for datasets stored under a different naming scheme.
"""

import os
import random
from glob import glob

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

# Default layout (relative to ``data_root``).
COMPLETE_SUBDIR = "complete"      # holds complete/{id}/...
OCCLUSION_SUBDIR = "partial"      # holds partial/{id}{OCCLUSION_SUFFIX}/...
OCCLUSION_SUFFIX = "_0"           # occlusion realization suffix on the id folder
VIEW_SUBDIR = "train"             # subdir of each sample that holds the view PNGs
# Samples with integer id <= TRAIN_MAX_ID go to train; the rest go to validation.
TRAIN_MAX_ID = 800


def _resolve_data_root(data_root):
    root = data_root or os.environ.get("AOCCPLANT_DATA_ROOT")
    if not root:
        raise ValueError(
            "No dataset root provided. Pass data_root=... or set the "
            "AOCCPLANT_DATA_ROOT environment variable. The directory must "
            f"contain '{COMPLETE_SUBDIR}/' and '{OCCLUSION_SUBDIR}/'."
        )
    return root


class PairedTransform:
    """Apply identical augmentation to a (complete, partial) image pair."""

    def __init__(self, image_size, scale_range=(0.95, 1.05)):
        self.image_size = image_size
        self.scale_range = scale_range

    def __call__(self, complete_img, partial_img):
        # Generate random parameters once, then apply to both images.
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        flip = random.random() < 0.5

        complete_img = self._apply_transforms(complete_img, scale, flip)
        partial_img = self._apply_transforms(partial_img, scale, flip)

        return complete_img, partial_img

    def _apply_transforms(self, img, scale, flip):
        # Resize with scaling
        w, h = img.size
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)

        # Flip horizontally
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        # Crop to target size (center crop)
        w, h = img.size
        left = (w - self.image_size[0]) // 2
        top = (h - self.image_size[1]) // 2
        right = left + self.image_size[0]
        bottom = top + self.image_size[1]

        # Ensure we don't crop outside the image
        if left < 0:
            left = 0
            right = self.image_size[0]
        if top < 0:
            top = 0
            bottom = self.image_size[1]
        if right > w:
            right = w
            left = w - self.image_size[0]
        if bottom > h:
            bottom = h
            top = h - self.image_size[1]

        img = img.crop((left, top, right, bottom))

        # Ensure final size is correct
        if img.size != self.image_size:
            img = img.resize(self.image_size, Image.BILINEAR)

        return img


class PairedImageDataset(Dataset):
    """Pairs each occluded silhouette with its complete ground-truth mask."""

    def __init__(self, image_size=(256, 256), augment=False, is_gray=True,
                 stage="train", branch="init", scale_range=(0.95, 1.05),
                 enable_scaling=False, data_root=None,
                 complete_subdir=COMPLETE_SUBDIR, occlusion_subdir=OCCLUSION_SUBDIR,
                 occlusion_suffix=OCCLUSION_SUFFIX, view_subdir=VIEW_SUBDIR,
                 train_max_id=TRAIN_MAX_ID):
        self.image_size = image_size
        self.augment = augment
        self.is_gray = is_gray
        self.stage = stage
        self.branch = branch
        self.scale_range = scale_range
        self.enable_scaling = enable_scaling
        self.data_root = _resolve_data_root(data_root)

        # Augmentation transforms
        if self.augment:
            scale_range = self.scale_range if self.enable_scaling else (1.0, 1.0)
            self.paired_transform = PairedTransform(
                image_size=self.image_size,
                scale_range=scale_range,
            )
        else:
            self.paired_transform = None

        complete_root = os.path.join(self.data_root, complete_subdir)
        occlusion_root = os.path.join(self.data_root, occlusion_subdir)
        if not os.path.isdir(complete_root):
            raise FileNotFoundError(
                f"Expected complete renderings at '{complete_root}'. Set data_root "
                "to a directory containing "
                f"'{complete_subdir}/' and '{occlusion_subdir}/'."
            )

        sample_names = sorted(
            d for d in os.listdir(complete_root)
            if os.path.isdir(os.path.join(complete_root, d))
        )

        self.paths = []
        desc = f"Loading {self.stage} pairs"
        for name in tqdm(sample_names, desc=desc):
            if not self._in_split(name, train_max_id):
                continue
            complete_view_dir = os.path.join(complete_root, name, view_subdir)
            occ_view_dir = os.path.join(
                occlusion_root, f"{name}{occlusion_suffix}", view_subdir
            )
            if not os.path.isdir(complete_view_dir):
                continue
            for complete_img_path in glob(os.path.join(complete_view_dir, "*.png")):
                partial_img_path = os.path.join(
                    occ_view_dir, os.path.basename(complete_img_path)
                )
                if os.path.exists(partial_img_path):
                    self.paths.append((complete_img_path, partial_img_path))

    def _in_split(self, name, train_max_id):
        """Return True if sample ``name`` belongs to the current stage's split."""
        try:
            is_train = int(name) <= train_max_id
        except ValueError:
            is_train = True  # non-numeric ids default to the training split
        return (self.stage == "train") == is_train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        complete_img_path, partial_img_path = self.paths[idx]

        # Load images
        mode = "L" if self.is_gray else "RGB"
        complete_img = Image.open(complete_img_path).convert(mode)
        partial_img = Image.open(partial_img_path).convert(mode)

        # Apply augmentation if enabled
        if self.augment and self.paired_transform is not None:
            complete_img, partial_img = self.paired_transform(complete_img, partial_img)
        else:
            complete_img = complete_img.resize(self.image_size)
            partial_img = partial_img.resize(self.image_size)

        # Convert to binary tensors (plant = 0, background = 1)
        complete_img = self.img_to_binary_tensor(complete_img, self.image_size)
        partial_img = self.img_to_binary_tensor(partial_img, self.image_size)

        return {
            "complete_img": complete_img,
            "partial_img": partial_img,
            "complete_img_path": complete_img_path,
        }

    @staticmethod
    def img_to_binary_tensor(img, target_size=(256, 256)):
        if img.size != target_size:
            img = img.resize(target_size)
        tensor = T.functional.to_tensor(img)  # [0, 1] range
        return (tensor > 0.5).float()
