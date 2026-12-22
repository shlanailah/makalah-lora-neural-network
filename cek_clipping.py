"""Membandingkan LoRA (lr 0,05) dengan dan tanpa gradient clipping.

    python cek_clipping.py          # Fashion-MNIST, sekitar 4-5 menit
    python cek_clipping.py --toy    # uji cepat dengan digit 8 x 8

Butuh bobot W0 dari E1 (weights/w0_source.npz).
Hasil disimpan ke results/cek_clipping.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

import data
from model import MLP, load_weights
from train import train

ROOT = Path(__file__).resolve().parent
TOY = "--toy" in sys.argv
TAG = "_toy" if TOY else ""
EPOCHS = 20 if TOY else 5
RANKS = [4, 8, 16] if TOY else [4, 8, 16, 32]


def dead_relu_fraction(model: MLP, X: np.ndarray) -> float:
    """Bagian neuron tersembunyi yang keluarannya 0 untuk semua X."""
    model.forward(X)
    alive = np.concatenate([mask.any(axis=0) for mask in model._masks])
    return float(1.0 - alive.mean())


def main() -> None:
    np.seterr(all="ignore")  # tanpa clipping, nilai bisa overflow
    W0 = load_weights(ROOT / f"weights{TAG}" / "w0_source.npz")
    X, y, Xt, yt = data.load("digits_flip" if TOY else "fashion")
    rows = []
    print(f"{'clipping':>9} {'rank':>4} {'seed':>4} {'loss ep.1':>10} {'akurasi':>8} {'ReLU mati':>9}")
    for clip in (None, 5.0):
        for rank in RANKS:
            for seed in (0, 1, 2):
                m = MLP.lora_from_weights(W0, rank=rank, seed=seed)
                h = train(m, X, y, epochs=EPOCHS, lr=0.05, clip_norm=clip, seed=seed, verbose=False)
                row = {"clip_norm": clip, "rank": rank, "seed": seed,
                       "loss_epoch1": h["train_loss"][0], "accuracy": m.accuracy(Xt, yt),
                       "dead_relu": dead_relu_fraction(m, Xt)}
                rows.append(row)
                print(f"{'tanpa' if clip is None else 'dengan':>9} {rank:4d} {seed:4d} "
                      f"{row['loss_epoch1']:10.3f} {row['accuracy']*100:7.2f}% {row['dead_relu']*100:8.1f}%")
    out = ROOT / f"results{TAG}" / "cek_clipping.json"
    out.write_text(json.dumps(rows, indent=2))
    for clip, name in ((None, "tanpa"), (5.0, "dengan")):
        n = [r for r in rows if r["clip_norm"] == clip]
        print(f"\n{name} clipping: {sum(r['accuracy'] < 0.15 for r in n)} dari {len(n)} run macet (akurasi < 15%)")


if __name__ == "__main__":
    main()
