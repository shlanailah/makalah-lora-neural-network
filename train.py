"""Loop pelatihan: mini-batch SGD dengan momentum."""

import time

import numpy as np

from model import MLP


def train(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int = 128,
    momentum: float = 0.9,
    clip_norm: float | None = 5.0,
    seed: int = 0,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    verbose: bool = True,
) -> dict:
    """Melatih parameter yang tidak dibekukan.

    Update momentum:  v <- momentum * v - lr * grad ;  param <- param + v

    Gradient clipping: kalau norma gabungan semua gradien melebihi clip_norm,
    semua gradien dikecilkan dengan faktor yang sama (arahnya tetap). Ini
    mencegah langkah raksasa di awal fine-tuning, saat model lama masih
    sangat yakin tetapi salah pada tugas baru (loss awal bisa > 9).

    Mengembalikan riwayat loss per epoch, akurasi uji, dan waktu latih.
    """
    rng = np.random.default_rng(seed)
    velocity = {id(arr): np.zeros_like(arr) for _, _, arr in model.parameters()}
    history = {"train_loss": [], "test_acc": []}
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        losses = []
        for i in range(0, len(X), batch_size):
            idx = order[i : i + batch_size]
            losses.append(model.loss_and_backward(X[idx], y[idx]))
            factor = 1.0
            if clip_norm is not None:
                total = np.sqrt(sum(float(np.sum(layer.grads[name] ** 2))
                                    for layer, name, _ in model.parameters()))
                if total > clip_norm:
                    factor = clip_norm / total
            for layer, name, arr in model.parameters():
                v = velocity[id(arr)]
                v *= momentum
                v -= (lr * factor) * layer.grads[name]
                arr += v  # update di tempat, sehingga array di lapisan ikut berubah

        history["train_loss"].append(float(np.mean(losses)))
        if X_test is not None:
            history["test_acc"].append(model.accuracy(X_test, y_test))
        if verbose:
            acc = f", akurasi uji {history['test_acc'][-1]:.4f}" if X_test is not None else ""
            print(f"  epoch {epoch:2d}: loss {history['train_loss'][-1]:.4f}{acc}")

    history["train_seconds"] = time.perf_counter() - start
    return history
