"""Handwritten digits (MNIST) for the episodes that train on them. Same split as the playground: 54,000 to train,
6,000 to validate (a fixed shuffle, seed 123), 10,000 to test. The four files are read from .mnist/ at the top of
this repo and downloaded there the first time (about 11 MB)."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parents[2] / ".mnist"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def _file(name):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print(f"downloading {URL}{name}")
        urllib.request.urlretrieve(URL + name, path)
    return gzip.open(path).read()


def mnist(split):
    X = np.frombuffer(_file(f"{split}-images-idx3-ubyte.gz"), np.uint8, offset=16).reshape(-1, 784)
    y = np.frombuffer(_file(f"{split}-labels-idx1-ubyte.gz"), np.uint8, offset=8).astype(np.int64)
    return torch.tensor(X, dtype=torch.float32) / 255, torch.tensor(y)


def mnist_splits():
    X, y = mnist("train")
    perm = torch.tensor(np.random.default_rng(123).permutation(len(y)))
    return (X[perm[6000:]], y[perm[6000:]]), (X[perm[:6000]], y[perm[:6000]]), mnist("t10k")
