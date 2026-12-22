"""Multilayer perceptron: Dense/LoRADense -> ReLU -> ... -> Dense -> softmax.

Loss: cross-entropy rata-rata per contoh. Gradien softmax + cross-entropy
digabung karena hasilnya sederhana: dL/dz = (p - onehot(y)) / N.
"""

import numpy as np

from layers import Dense, LoRADense

Layer = Dense | LoRADense


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)  # stabil numerik, hasil tidak berubah
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-12
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + eps)))


class MLP:
    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers
        self._masks: list[np.ndarray] = []

    @classmethod
    def create(cls, sizes: list[int], seed: int) -> "MLP":
        """sizes misalnya [784, 256, 128, 10]."""
        rng = np.random.default_rng(seed)
        layers = [Dense(n_in, n_out, rng) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
        return cls(layers)

    # ---------- forward dan backward ----------
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Mengembalikan logit (sebelum softmax)."""
        self._masks = []
        h = X
        for i, layer in enumerate(self.layers):
            h = layer.forward(h)
            if i < len(self.layers) - 1:  # ReLU kecuali lapisan terakhir
                mask = h > 0
                self._masks.append(mask)
                h = h * mask
        return h

    def loss_and_backward(self, X: np.ndarray, y: np.ndarray) -> float:
        logits = self.forward(X)
        probs = softmax(logits)
        loss = cross_entropy(probs, y)

        delta = probs
        delta[np.arange(len(y)), y] -= 1.0
        delta /= len(y)

        for i in range(len(self.layers) - 1, -1, -1):
            delta = self.layers[i].backward(delta)
            if i > 0:
                delta = delta * self._masks[i - 1]  # turunan ReLU
        return loss

    # ---------- evaluasi ----------
    def predict(self, X: np.ndarray, batch: int = 2048) -> np.ndarray:
        out = [self.forward(X[i : i + batch]).argmax(axis=1) for i in range(0, len(X), batch)]
        return np.concatenate(out)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        return cross_entropy(softmax(self.forward(X)), y)

    # ---------- parameter ----------
    def parameters(self) -> list[tuple[Layer, str, np.ndarray]]:
        """Daftar (lapisan, nama, array) untuk semua parameter yang dilatih."""
        return [(layer, name, arr) for layer in self.layers for name, arr in layer.params().items()]

    def n_trainable(self) -> int:
        return sum(arr.size for _, _, arr in self.parameters())

    def weights(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Bobot efektif (W, b) tiap lapisan, untuk disimpan atau dianalisis."""
        return [(layer.effective_weight().copy(), layer.b.copy()) for layer in self.layers]

    @classmethod
    def from_weights(cls, weights: list[tuple[np.ndarray, np.ndarray]], seed: int = 0) -> "MLP":
        rng = np.random.default_rng(seed)
        layers = []
        for W, b in weights:
            layer = Dense(W.shape[1], W.shape[0], rng)
            layer.W, layer.b = W.copy(), b.copy()
            layers.append(layer)
        return cls(layers)

    @classmethod
    def lora_from_weights(
        cls,
        weights: list[tuple[np.ndarray, np.ndarray]],
        rank: int,
        seed: int,
        scale: float = 1.0,
    ) -> "MLP":
        """Bungkus setiap lapisan dengan LoRA rank r (rank dipotong ke batas lapisan)."""
        rng = np.random.default_rng(seed)
        layers = [
            LoRADense(W, b, min(rank, *W.shape), rng, scale=scale) for W, b in weights
        ]
        return cls(layers)


def save_weights(path, weights: list[tuple[np.ndarray, np.ndarray]]) -> None:
    arrays = {}
    for i, (W, b) in enumerate(weights):
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    np.savez(path, **arrays)


def load_weights(path) -> list[tuple[np.ndarray, np.ndarray]]:
    data = np.load(path)
    n = len([k for k in data.files if k.startswith("W")])
    return [(data[f"W{i}"], data[f"b{i}"]) for i in range(n)]
