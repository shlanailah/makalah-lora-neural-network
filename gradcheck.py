"""Gradient check: membandingkan gradien hasil rumus dengan beda hingga.

    gradien numerik = (L(w + eps) - L(w - eps)) / (2 eps)

Kalau galat relatif kecil (di bawah ~1e-5 dengan float64), rumus backward
benar. Jalankan:  python gradcheck.py
"""

import numpy as np

import layers
from model import MLP


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def check(model: MLP, X: np.ndarray, y: np.ndarray, eps: float = 1e-5, samples: int = 20) -> float:
    model.loss_and_backward(X, y)
    analytic = {(id(layer), name): layer.grads[name].copy() for layer, name, _ in model.parameters()}

    rng = np.random.default_rng(0)
    worst = 0.0
    for layer, name, arr in model.parameters():
        for _ in range(samples):
            idx = tuple(rng.integers(0, s) for s in arr.shape)
            original = arr[idx]
            arr[idx] = original + eps
            plus = model.loss(X, y)
            arr[idx] = original - eps
            minus = model.loss(X, y)
            arr[idx] = original
            numeric = (plus - minus) / (2 * eps)
            err = relative_error(np.array(numeric), np.array(analytic[(id(layer), name)][idx]))
            worst = max(worst, err)
        print(f"  {type(layer).__name__:9s} {name}: OK sampai sejauh ini, galat terbesar {worst:.2e}")
    return worst


def main() -> None:
    # float64 supaya beda hingga akurat
    rng = np.random.default_rng(1)
    X = rng.normal(size=(16, 12))
    y = rng.integers(0, 4, size=16)

    print("Dense MLP 12 -> 8 -> 6 -> 4")
    dense = MLP.create([12, 8, 6, 4], seed=0)
    for layer in dense.layers:
        layer.W = layer.W.astype(np.float64)
        layer.b = layer.b.astype(np.float64)
    err_dense = check(dense, X, y)

    print("\nLoRA r = 3 di atas bobot yang sama")
    lora = MLP.lora_from_weights(dense.weights(), rank=3, seed=0, scale=1.5)
    for layer in lora.layers:
        assert isinstance(layer, layers.LoRADense)
        layer.A = layer.A.astype(np.float64)
        layer.W0 = layer.W0.astype(np.float64)
        layer.b = layer.b.astype(np.float64)
        # B tidak dibiarkan nol, supaya gradien A juga teruji
        layer.B = rng.normal(0.0, 0.1, size=layer.B.shape)
    err_lora = check(lora, X, y)

    ok = max(err_dense, err_lora) < 1e-5
    print(f"\nHasil: {'LULUS' if ok else 'GAGAL'} (galat terbesar {max(err_dense, err_lora):.2e})")


if __name__ == "__main__":
    main()
