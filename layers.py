"""Lapisan neural network: Dense biasa dan LoRADense.

Konvensi ukuran (mengikuti notasi makalah, h = W x + b):
    X   : (N, n)   satu baris = satu contoh, n = jumlah input
    W   : (m, n)   m = jumlah output
    out : (N, m)   out = X @ W.T + b

Pada backward, `delta` = dL/d(out) berukuran (N, m). Rumus gradiennya:
    dL/dW = delta.T @ X        (versi batch dari  delta x^T)
    dL/db = jumlah delta per kolom
    dL/dX = delta @ W          (versi batch dari  W^T delta)
"""

import numpy as np


class Dense:
    """Lapisan penuh: out = X W^T + b."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator) -> None:
        # Inisialisasi He: cocok untuk aktivasi ReLU
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_out, n_in)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.trainable = {"W": True, "b": True}
        self._X: np.ndarray | None = None
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._X = X
        return X @ self.W.T + self.b

    def backward(self, delta: np.ndarray) -> np.ndarray:
        X = self._X
        self.grads = {}
        if self.trainable["W"]:
            self.grads["W"] = delta.T @ X
        if self.trainable["b"]:
            self.grads["b"] = delta.sum(axis=0)
        return delta @ self.W

    def params(self) -> dict[str, np.ndarray]:
        """Parameter yang dilatih (yang dibekukan tidak ikut)."""
        return {k: getattr(self, k) for k, on in self.trainable.items() if on}

    def freeze(self, weight: bool = True, bias: bool = False) -> None:
        self.trainable["W"] = not weight
        self.trainable["b"] = not bias

    def effective_weight(self) -> np.ndarray:
        return self.W


class LoRADense:
    """Lapisan dengan adaptasi rank rendah: W = W0 + scale * B A.

    W0 (m x n) dibekukan. Yang dilatih hanya
        A : (r, n)  diawali acak kecil
        B : (m, r)  diawali NOL, sehingga di awal W = W0 persis
        b : (m,)    bias
    Karena BA = (m x r)(r x n), rank perubahan bobot paling banyak r.

    Forward:   Z   = X A^T                 (N, r)
               out = X W0^T + scale * Z B^T + b
    Backward (delta = dL/d out):
               dL/dB = scale * delta^T Z
               dZ    = scale * delta B
               dL/dA = dZ^T X
               dL/dX = delta W0 + dZ A
    """

    def __init__(
        self,
        W0: np.ndarray,
        b0: np.ndarray,
        rank: int,
        rng: np.random.Generator,
        scale: float = 1.0,
    ) -> None:
        n_out, n_in = W0.shape
        if not 1 <= rank <= min(n_out, n_in):
            raise ValueError(f"rank harus 1..{min(n_out, n_in)}, diberikan {rank}")
        self.W0 = W0.copy()
        self.b = b0.copy()
        self.rank = rank
        self.scale = scale
        self.A = rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(rank, n_in)).astype(np.float32)
        self.B = np.zeros((n_out, rank), dtype=np.float32)
        self._X: np.ndarray | None = None
        self._Z: np.ndarray | None = None
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._X = X
        self._Z = X @ self.A.T
        return X @ self.W0.T + self.scale * (self._Z @ self.B.T) + self.b

    def backward(self, delta: np.ndarray) -> np.ndarray:
        X, Z = self._X, self._Z
        dZ = self.scale * (delta @ self.B)
        self.grads = {
            "B": self.scale * (delta.T @ Z),
            "A": dZ.T @ X,
            "b": delta.sum(axis=0),
        }
        return delta @ self.W0 + dZ @ self.A

    def params(self) -> dict[str, np.ndarray]:
        return {"A": self.A, "B": self.B, "b": self.b}

    def delta_weight(self) -> np.ndarray:
        """Perubahan bobot hasil LoRA, Delta W = scale * B A."""
        return self.scale * (self.B @ self.A)

    def effective_weight(self) -> np.ndarray:
        return self.W0 + self.delta_weight()

    def n_trainable(self) -> int:
        return self.A.size + self.B.size + self.b.size
