"""Load the three datasets and create reproducible splits."""

import gzip
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit


DATA = Path("data")
IMAGE_URLS = {
    "FashionMNIST": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "MNIST": "https://storage.googleapis.com/cvdf-datasets/mnist/",
}
CONCRETE_URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"


CLASSES = {
    "FashionMNIST": (
        "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
    ),
    "MNIST": tuple(map(str, range(10))),
}


TEST_SEED = 2026
TEST_IMAGES_PER_CLASS = 100


def cached_file(path, url):
    """Download missing data without replacing an existing snapshot."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        print(f"Downloading {path.name}", flush=True)
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            copyfileobj(response, output)
        temporary.replace(path)
    return path


def load_concrete():
    with ZipFile(cached_file(DATA / "concrete.zip", CONCRETE_URL)) as archive:
        with archive.open("Concrete_Data.xls") as workbook:
            data = pd.read_excel(workbook)
    data.columns = [
        "cement", "slag", "fly_ash", "water", "superplasticizer",
        "coarse_aggregate", "fine_aggregate", "age", "strength",
    ]
    return data


def split_rows(rows, groups, fraction, seed):
    # Identical predictor rows stay together in the same split.
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    keep, holdout = next(splitter.split(rows, groups=groups[rows]))
    return rows[keep], rows[holdout]


def read_split(dataset, split):
    """Read the local IDX files, skipping the image and label headers."""
    directory = DATA / "images" / dataset
    image_name = f"{split}-images-idx3-ubyte.gz"
    label_name = f"{split}-labels-idx1-ubyte.gz"
    source = IMAGE_URLS[dataset]
    with gzip.open(cached_file(directory / image_name, source + image_name), "rb") as file:
        images = np.frombuffer(file.read(), dtype=np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with gzip.open(cached_file(directory / label_name, source + label_name), "rb") as file:
        labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)
    return images, labels


def sample_by_class(labels, count, seed):
    rng = np.random.default_rng(seed)
    return np.stack([
        rng.choice(np.flatnonzero(labels == label), count, replace=False)
        for label in range(10)
    ])


def tensors(images, labels, ids):
    # Scale pixel values to [-1, 1]. This layout speeds up CPU convolutions.
    x = torch.from_numpy(images[ids]).float() / 127.5 - 1
    x = x.contiguous(memory_format=torch.channels_last)
    y = torch.from_numpy(labels[ids].astype(np.int64))
    return x, y
