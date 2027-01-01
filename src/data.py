"""Download EuroSAT (RGB) from Zenodo, load it in memory and split it."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
SEED = 42


def find_image_dir():
    """Folder that contains one subfolder per class."""
    return next((p.parent for p in DATA.rglob("Forest") if p.is_dir()), None)


def download():
    if find_image_dir():
        return
    DATA.mkdir(exist_ok=True)
    zip_path = DATA / "EuroSAT_RGB.zip"
    print("Downloading", URL)
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)
    if hashlib.md5(zip_path.read_bytes()).hexdigest() != MD5:
        raise ValueError("Checksum mismatch: delete the zip and try again")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)


def load_images():
    download()
    ds = ImageFolder(find_image_dir())
    images = np.stack([np.array(img) for img, _ in ds])
    # PyTorch expects (number, channels, height, width)
    images = torch.from_numpy(images).permute(0, 3, 1, 2)
    return images, torch.tensor(ds.targets), ds.classes


def split_indices(labels):
    """Stratified 70 / 15 / 15: every class keeps its share in each part."""
    idx = np.arange(len(labels))
    train, rest = train_test_split(
        idx, test_size=0.30, stratify=labels, random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.50, stratify=labels[rest], random_state=SEED
    )
    return train, val, test
