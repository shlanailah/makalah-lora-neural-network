"""Memuat MNIST dan Fashion-MNIST.

Data diambil sekali dari OpenML lewat scikit-learn, lalu disimpan ke
data/<nama>.npz supaya pemanggilan berikutnya tidak perlu internet.
Kedua dataset berisi citra grayscale 28 x 28 (784 piksel) dengan 10 kelas;
urutan di OpenML sudah standar: 60.000 data latih lalu 10.000 data uji.
"""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

OPENML_NAMES = {
    "mnist": "mnist_784",
    "fashion": "Fashion-MNIST",
}

N_TRAIN = 60_000


def _download(name: str) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import fetch_openml

    print(f"Mengunduh {name} dari OpenML (sekali saja)...")
    bunch = fetch_openml(OPENML_NAMES[name], version=1, as_frame=False, parser="auto")
    images = bunch.data.astype(np.uint8)
    labels = bunch.target.astype(np.int64)
    return images, labels


def _load_toy(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dataset mini untuk uji cepat tanpa internet (mode --toy).

    "digits"      : digit 8 x 8 bawaan scikit-learn (1.797 citra)
    "digits_flip" : citra yang sama, dicerminkan dan warnanya dibalik,
                    sebagai "tugas baru" tiruan
    Hanya untuk memastikan program jalan, BUKAN untuk hasil makalah.
    """
    from sklearn.datasets import load_digits

    digits = load_digits()
    X = (digits.images / 16.0).astype(np.float32)
    if name == "digits_flip":
        X = 1.0 - X[:, :, ::-1]
    X = X.reshape(len(X), -1)
    y = digits.target.astype(np.int64)
    return X[:1500], y[:1500], X[1500:], y[1500:]


def load(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mengembalikan (X_train, y_train, X_test, y_test).

    X berukuran (N, 784) bertipe float32 dengan nilai 0..1,
    y berukuran (N,) berisi label 0..9.
    """
    if name in ("digits", "digits_flip"):
        return _load_toy(name)
    if name not in OPENML_NAMES:
        raise ValueError(f"Dataset tidak dikenal: {name}. Pilih: {list(OPENML_NAMES)}")

    cache = DATA_DIR / f"{name}.npz"
    if cache.exists():
        stored = np.load(cache)
        images, labels = stored["images"], stored["labels"]
    else:
        images, labels = _download(name)
        DATA_DIR.mkdir(exist_ok=True)
        np.savez_compressed(cache, images=images, labels=labels)

    X = images.astype(np.float32) / 255.0
    return X[:N_TRAIN], labels[:N_TRAIN], X[N_TRAIN:], labels[N_TRAIN:]


def subsample(X: np.ndarray, y: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Ambil n contoh acak (dipakai untuk eksperimen data sedikit, E5)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=n, replace=False)
    return X[idx], y[idx]
