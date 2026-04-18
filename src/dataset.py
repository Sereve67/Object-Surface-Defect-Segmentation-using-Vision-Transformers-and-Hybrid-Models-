from dataclasses import dataclass
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class GenericSample:
    image_path: str
    mask_path: str | None

    def to_metadata(self):
        return {
            "image_path": self.image_path,
            "mask_path": self.mask_path or "",
        }



@dataclass(frozen=True)
class MVTecSample:
    category: str
    defect_type: str
    image_path: str
    mask_path: str | None
    is_anomaly: bool
    source_split: str

    @property
    def filename(self):
        return Path(self.image_path).name

    def to_metadata(self):
        return {
            "category": self.category,
            "defect_type": self.defect_type,
            "image_path": self.image_path,
            "mask_path": self.mask_path or "",
            "is_anomaly": self.is_anomaly,
            "source_split": self.source_split,
            "filename": self.filename,
        }


# ─────────────────────────────────────────────
# UTIL FUNCTIONS
# ─────────────────────────────────────────────

def _iter_image_files(folder):
    if not folder.exists():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def xml_to_mask(xml_path, image_shape):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        if bbox is None:
            continue

        xmin = int(float(bbox.find("xmin").text))
        ymin = int(float(bbox.find("ymin").text))
        xmax = int(float(bbox.find("xmax").text))
        ymax = int(float(bbox.find("ymax").text))

        mask[ymin:ymax, xmin:xmax] = 1

    return mask


# ─────────────────────────────────────────────
# MVTec LOADER
# ─────────────────────────────────────────────

def discover_mvtec_samples(root_dir):
    root = Path(root_dir)
    samples = []

    for category_dir in root.iterdir():
        if not category_dir.is_dir():
            continue

        category = category_dir.name

        # TRAIN GOOD
        for img_path in _iter_image_files(category_dir / "train" / "good"):
            samples.append(
                MVTecSample(category, "good", str(img_path), None, False, "train")
            )

        # TEST
        test_root = category_dir / "test"
        gt_root = category_dir / "ground_truth"

        if not test_root.exists():
            continue

        for defect_dir in test_root.iterdir():
            if not defect_dir.is_dir():
                continue

            defect_type = defect_dir.name

            for img_path in _iter_image_files(defect_dir):
                if defect_type == "good":
                    samples.append(
                        MVTecSample(category, "good", str(img_path), None, False, "test")
                    )
                else:
                    mask_path = gt_root / defect_type / f"{img_path.stem}_mask.png"
                    if mask_path.exists():
                        samples.append(
                            MVTecSample(
                                category,
                                defect_type,
                                str(img_path),
                                str(mask_path),
                                True,
                                "test",
                            )
                        )

    print(f"MVTec Loaded: {len(samples)}")
    return samples


# ─────────────────────────────────────────────
# DAGM LOADER
# ─────────────────────────────────────────────

def load_dagm(root_dir):
    root = Path(root_dir)
    samples = []

    if not root.exists():
        print("⚠️ DAGM not found")
        return samples

    for class_dir in root.iterdir():
        if not class_dir.is_dir():
            continue

        for split in ["Train", "Test"]:
            img_dir = class_dir / split
            label_dir = img_dir / "Label"

            if not img_dir.exists():
                continue

            for img_path in _iter_image_files(img_dir):
                if "Label" in img_path.parts:
                    continue

                if label_dir.exists():
                    masks = list(label_dir.glob(f"{img_path.stem}*"))
                    if masks:
                        samples.append(
                            GenericSample(str(img_path), str(masks[0]))
                        )

    print(f"DAGM Loaded: {len(samples)}")
    return samples


# ─────────────────────────────────────────────
# NEU LOADER (FIXED)
# ─────────────────────────────────────────────

def load_neu(root_dir):
    root = Path(root_dir)
    samples = []

    for split in ["train", "validation"]:
        split_dir = root / split
        img_root = split_dir / "images"
        ann_root = split_dir / "annotations"

        if not img_root.exists() or not ann_root.exists():
            continue

        xml_files = list(ann_root.glob("*.xml"))

        for class_dir in img_root.iterdir():
            if not class_dir.is_dir():
                continue

            for img_path in _iter_image_files(class_dir):
                matched_xml = None

                for xml in xml_files:
                    if img_path.stem in xml.stem:
                        matched_xml = xml
                        break

                if matched_xml:
                    samples.append(
                        GenericSample(str(img_path), str(matched_xml))
                    )

    print(f"NEU Loaded: {len(samples)}")
    return samples



# ─────────────────────────────────────────────
# COMBINED LOADER
# ─────────────────────────────────────────────

def load_all_datasets(mvtec_root, dagm_root, neu_root):
    mvtec = discover_mvtec_samples(mvtec_root)
    dagm = load_dagm(dagm_root)
    neu = load_neu(neu_root)

    all_samples = mvtec + dagm + neu
    print(f"Total Combined Dataset: {len(all_samples)}")

    return all_samples


# ─────────────────────────────────────────────
# SPLIT
# ─────────────────────────────────────────────

def split_samples(samples, val_ratio=0.15, test_ratio=0.15, seed=42):
    rng = random.Random(seed)
    samples = list(samples)
    rng.shuffle(samples)

    n = len(samples)
    val_size = int(n * val_ratio)
    test_size = int(n * test_ratio)

    val_samples = samples[:val_size]
    test_samples = samples[val_size:val_size + test_size]
    train_samples = samples[val_size + test_size:]

    return train_samples, val_samples, test_samples


# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────

def get_transforms(phase, image_size=DEFAULT_IMAGE_SIZE):
    if phase == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.RandomBrightnessContrast(p=0.4),  # was 0.2
            A.GaussNoise(p=0.2),                # add noise
            A.ElasticTransform(p=0.2),          # helps with defect shapes
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────
# DATASET CLASS (FINAL)
# ─────────────────────────────────────────────

class SurfaceDefectDataset(Dataset):
    def __init__(self, samples, phase="train", image_size=DEFAULT_IMAGE_SIZE):
        self.samples = samples
        self.transform = get_transforms(phase, image_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = cv2.imread(sample.image_path)
        if image is None:
            raise FileNotFoundError(sample.image_path)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # ✅ FIXED MASK HANDLING
        if sample.mask_path:
            if sample.mask_path.endswith(".xml"):
                mask = xml_to_mask(sample.mask_path, image.shape)
            else:
                mask = cv2.imread(sample.mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(sample.mask_path)
                mask = (mask > 0).astype(np.float32)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.float32)

        transformed = self.transform(image=image, mask=mask)

        image = transformed["image"].float()
        mask = transformed["mask"]

        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask)

        mask = mask.float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image, mask


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────

def preprocess_image_for_inference(image_bgr, image_size=DEFAULT_IMAGE_SIZE):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size))

    norm = resized.astype(np.float32) / 255.0
    norm = (norm - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)

    tensor = torch.from_numpy(norm).permute(2, 0, 1).float()
    return tensor