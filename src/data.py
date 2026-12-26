"""Dataset loading and normalization.

The default loader is bit-for-bit identical to ``load_data()`` from the legacy
root scripts (CIFAR-10, pixels scaled to [-1, 1], one-hot labels).

Optional datasets (Fashion-MNIST / SVHN) are provided for generalization
checks.  Fashion-MNIST is padded to 32x32 and replicated to 3 channels so the
same 3-layer conv model can be used without architectural changes.
"""
from __future__ import annotations

import os
from pathlib import Path

# Keep Keras dataset cache inside the repository root.
os.environ.setdefault(
    "KERAS_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "keras")
)

import numpy as np


def _normalize(images):
    return (images.astype(np.float32) / 127.5) - 1.0


def load_cifar10():
    """Exact replica of the legacy ``load_data`` (CIFAR-10)."""
    from tensorflow.keras.datasets import cifar10

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train = _normalize(x_train)
    x_test = _normalize(x_test)
    y_train_oh = np.eye(10, dtype=np.float32)[y_train.squeeze()]
    y_test_oh = np.eye(10, dtype=np.float32)[y_test.squeeze()]
    return (x_train, y_train_oh, y_train.squeeze()), (x_test, y_test_oh, y_test.squeeze())


def load_fashion_mnist():
    """Fashion-MNIST adapted to the 32x32x3 input of the photonic CNN.

    Images are zero-padded by 2 pixels on each side and replicated across 3
    channels; labels are one-hot encoded (10 classes).
    """
    from tensorflow.keras.datasets import fashion_mnist

    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    x_train = np.pad(x_train, ((0, 0), (2, 2), (2, 2)), mode="constant")
    x_test = np.pad(x_test, ((0, 0), (2, 2), (2, 2)), mode="constant")
    x_train = np.repeat(x_train[..., None], 3, axis=-1)
    x_test = np.repeat(x_test[..., None], 3, axis=-1)
    x_train = _normalize(x_train)
    x_test = _normalize(x_test)
    y_train_oh = np.eye(10, dtype=np.float32)[y_train.squeeze()]
    y_test_oh = np.eye(10, dtype=np.float32)[y_test.squeeze()]
    return (x_train, y_train_oh, y_train.squeeze()), (x_test, y_test_oh, y_test.squeeze())


def load_mnist():
    """MNIST adapted to the 32x32x3 input of the photonic CNN.

    Images are zero-padded by 2 pixels on each side (28x28 -> 32x32) and
    replicated across 3 channels; pixel normalization is [-1, 1] and labels
    are one-hot encoded (10 classes), matching the MNIST protocol.
    """
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = np.pad(x_train, ((0, 0), (2, 2), (2, 2)), mode="constant")
    x_test = np.pad(x_test, ((0, 0), (2, 2), (2, 2)), mode="constant")
    x_train = np.repeat(x_train[..., None], 3, axis=-1)
    x_test = np.repeat(x_test[..., None], 3, axis=-1)
    x_train = _normalize(x_train)
    x_test = _normalize(x_test)
    y_train_oh = np.eye(10, dtype=np.float32)[y_train.squeeze()]
    y_test_oh = np.eye(10, dtype=np.float32)[y_test.squeeze()]
    return (x_train, y_train_oh, y_train.squeeze()), (x_test, y_test_oh, y_test.squeeze())


def load_svhn():
    """SVHN (32x32x3, 10 classes) if the official cropped .mat files are cached.

    Requires ``scipy`` (``scipy.io.loadmat``).  The files are expected in
    ``~/.keras/datasets/svhn/`` or in the directory given by the
    ``SVHN_DIR`` environment variable, e.g. ``train_32x32.mat`` and
    ``test_32x32.mat`` from http://ufldl.stanford.edu/housenumbers/.
    """
    import os
    import scipy.io as sio

    svhn_dir = os.environ.get("SVHN_DIR", os.path.expanduser("~/.keras/datasets/svhn"))
    train_path = os.path.join(svhn_dir, "train_32x32.mat")
    test_path = os.path.join(svhn_dir, "test_32x32.mat")
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(
            f"SVHN .mat files not found in {svhn_dir}. Download train_32x32.mat "
            "and test_32x32.mat from http://ufldl.stanford.edu/housenumbers/."
        )
    tr = sio.loadmat(train_path)
    te = sio.loadmat(test_path)
    # SVHN arrays are NHWC -> transpose to HWC per image layout used here.
    x_train = np.transpose(tr["X"], (3, 0, 1, 2)).astype(np.float32)
    x_test = np.transpose(te["X"], (3, 0, 1, 2)).astype(np.float32)
    y_train = tr["y"].squeeze().astype(np.int64) % 10  # label 10 -> digit 0
    y_test = te["y"].squeeze().astype(np.int64) % 10
    x_train = _normalize(x_train)
    x_test = _normalize(x_test)
    y_train_oh = np.eye(10, dtype=np.float32)[y_train]
    y_test_oh = np.eye(10, dtype=np.float32)[y_test]
    return (x_train, y_train_oh, y_train), (x_test, y_test_oh, y_test)


_DATASETS = {
    "cifar10": load_cifar10,
    "mnist": load_mnist,
    "fashion_mnist": load_fashion_mnist,
    "svhn": load_svhn,
}


def load_data(dataset: str = "cifar10"):
    """Legacy-compatible entry point (CIFAR-10 by default)."""
    return _DATASETS[dataset]()


def load_dataset(dataset: str = "cifar10"):
    """Load one of the supported datasets by name."""
    if dataset not in _DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {sorted(_DATASETS)}")
    return _DATASETS[dataset]()
