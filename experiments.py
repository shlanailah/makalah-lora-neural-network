"""Eksperimen E1-E5 untuk makalah.

Contoh pemakaian:
    python experiments.py all                 # semua eksperimen, seed 0
    python experiments.py all --seeds 0 1 2   # diulang 3 seed
    python experiments.py e4                  # satu eksperimen saja
    python experiments.py all --toy           # uji cepat tanpa internet

Hasil disimpan ke results/<eksperimen>.json, bobot ke weights/*.npz.
Lalu buat grafik dengan:  python plots.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

import data
from model import MLP, load_weights, save_weights
from train import train

ROOT = Path(__file__).resolve().parent

# ---------------- konfigurasi ----------------
CONFIG = {
    "source": "mnist",
    "target": "fashion",
    "sizes": [784, 256, 128, 10],
    "pretrain_epochs": 10,
    "finetune_epochs": 5,
    "lr_pretrain": 0.05,
    # learning rate tiap metode dipilih dari grid ini memakai data validasi
    # (10% data latih target), BUKAN data uji, supaya perbandingannya adil
    "lr_grid": [0.01, 0.02, 0.05],
    "val_fraction": 0.1,
    "batch_size": 128,
    "ranks": [1, 2, 4, 8, 16, 32],
    "lowdata_n": 1000,
    "lowdata_epochs": 30,
    "lowdata_ranks": [4, 8],
}

TOY_OVERRIDES = {
    "source": "digits",
    "target": "digits_flip",
    "sizes": [64, 128, 64, 10],
    "pretrain_epochs": 30,
    "finetune_epochs": 20,
    "ranks": [1, 2, 4, 8, 16],
    "lowdata_n": 300,
    "lowdata_epochs": 40,
    "lowdata_ranks": [2, 4],
}


class Runner:
    def __init__(self, cfg: dict, seeds: list[int], tag: str) -> None:
        self.cfg = cfg
        self.seeds = seeds
        self.results_dir = ROOT / f"results{tag}"
        self.weights_dir = ROOT / f"weights{tag}"
        self.results_dir.mkdir(exist_ok=True)
        self.weights_dir.mkdir(exist_ok=True)
        self.src = data.load(cfg["source"])
        self.tgt = data.load(cfg["target"])

    # ---------- utilitas ----------
    def _save(self, name: str, obj: dict) -> None:
        path = self.results_dir / f"{name}.json"
        path.write_text(json.dumps(obj, indent=2))
        print(f"-> tersimpan di {path.relative_to(ROOT)}")

    def _w0(self) -> list:
        path = self.weights_dir / "w0_source.npz"
        if not path.exists():
            raise SystemExit("Bobot W0 belum ada. Jalankan dulu: python experiments.py e1")
        return load_weights(path)

    def _pick_lr(self, make_model, X, y, epochs: int, label: str) -> float:
        """Coba tiap lr di grid; latih di 90% data, nilai di 10% sisanya (validasi)."""
        rng = np.random.default_rng(12345)
        order = rng.permutation(len(X))
        n_val = int(len(X) * self.cfg["val_fraction"])
        val, tr = order[:n_val], order[n_val:]
        best_lr, best_acc = None, -1.0
        for lr in self.cfg["lr_grid"]:
            model = make_model()
            train(model, X[tr], y[tr], epochs=epochs, lr=lr, batch_size=self.cfg["batch_size"],
                  seed=0, verbose=False)
            acc = model.accuracy(X[val], y[val])
            if acc > best_acc:
                best_lr, best_acc = lr, acc
        print(f"  [{label}] lr terpilih {best_lr} (akurasi validasi {best_acc:.4f})")
        return best_lr

    def _fit(self, model: MLP, X, y, epochs: int, lr: float, seed: int) -> dict:
        Xt, yt = self.tgt[2], self.tgt[3]
        hist = train(model, X, y, epochs=epochs, lr=lr, batch_size=self.cfg["batch_size"],
                     seed=seed, X_test=Xt, y_test=yt)
        return {
            "lr": lr,
            "accuracy": hist["test_acc"][-1],
            "trainable_params": model.n_trainable(),
            "train_seconds": hist["train_seconds"],
            "train_loss": hist["train_loss"],
            "test_acc_per_epoch": hist["test_acc"],
        }

    # ---------- E1: latih model awal ----------
    def e1(self) -> None:
        print("\n=== E1: latih MLP di dataset sumber ===")
        X, y, Xt, yt = self.src
        model = MLP.create(self.cfg["sizes"], seed=0)
        hist = train(model, X, y, epochs=self.cfg["pretrain_epochs"], lr=self.cfg["lr_pretrain"],
                     batch_size=self.cfg["batch_size"], seed=0, X_test=Xt, y_test=yt)
        save_weights(self.weights_dir / "w0_source.npz", model.weights())
        self._save("e1", {
            "source_test_accuracy": hist["test_acc"][-1],
            "target_accuracy_without_adaptation": model.accuracy(self.tgt[2], self.tgt[3]),
            "total_params": model.n_trainable(),
            "train_seconds": hist["train_seconds"],
            "train_loss": hist["train_loss"],
        })

    # ---------- E2: tiga pembanding ----------
    def e2(self) -> None:
        print("\n=== E2: pembanding di dataset target ===")
        W0 = self._w0()
        X, y = self.tgt[0], self.tgt[1]
        epochs = self.cfg["finetune_epochs"]

        def output_only() -> MLP:
            m = MLP.from_weights(W0)
            for layer in m.layers[:-1]:
                layer.freeze(weight=True, bias=True)
            return m

        makers = {
            "scratch": lambda seed=0: MLP.create(self.cfg["sizes"], seed=100 + seed),
            "output_only": lambda seed=0: output_only(),
            "full": lambda seed=0: MLP.from_weights(W0),
        }
        labels = {"scratch": "(a) latih dari nol", "output_only": "(b) lapisan output saja",
                  "full": "(c) fine-tuning penuh"}
        lrs = {k: self._pick_lr(makers[k], X, y, epochs, labels[k]) for k in makers}

        out = {k: [] for k in makers}
        for seed in self.seeds:
            for key in makers:
                print(f"\n[seed {seed}] {labels[key]}")
                m = makers[key](seed)
                out[key].append(self._fit(m, X, y, epochs, lrs[key], seed))
                if key == "full":
                    save_weights(self.weights_dir / f"ft_full_s{seed}.npz", m.weights())
        self._save("e2", out)

    # ---------- E3: SVD dari Delta W ----------
    def e3(self) -> None:
        print("\n=== E3: analisis SVD dari Delta W = W_ft - W0 ===")
        W0 = self._w0()
        Xt, yt = self.tgt[2], self.tgt[3]
        out = []
        for seed in self.seeds:
            path = self.weights_dir / f"ft_full_s{seed}.npz"
            if not path.exists():
                raise SystemExit(f"{path.name} belum ada. Jalankan dulu: python experiments.py e2")
            Wft = load_weights(path)
            rng = np.random.default_rng(seed)
            layers_info = []
            for i, ((w0, _), (wft, _)) in enumerate(zip(W0, Wft)):
                dW = (wft - w0).astype(np.float64)
                s = np.linalg.svd(dW, compute_uv=False)
                # pembanding: matriks acak Gaussian berukuran dan norma Frobenius sama
                G = rng.normal(size=dW.shape)
                G *= np.linalg.norm(dW) / np.linalg.norm(G)
                s_rand = np.linalg.svd(G, compute_uv=False)
                energy = np.cumsum(s**2) / np.sum(s**2)
                energy_rand = np.cumsum(s_rand**2) / np.sum(s_rand**2)
                layers_info.append({
                    "layer": i,
                    "shape": list(dW.shape),
                    "frobenius_norm": float(np.linalg.norm(dW)),
                    "relative_change": float(np.linalg.norm(dW) / np.linalg.norm(w0)),
                    "singular_values": s.tolist(),
                    "singular_values_random": s_rand.tolist(),
                    "energy": energy.tolist(),
                    "energy_random": energy_rand.tolist(),
                    "rank_for_90pct_energy": int(np.searchsorted(energy, 0.90) + 1),
                    "rank_for_90pct_energy_random": int(np.searchsorted(energy_rand, 0.90) + 1),
                })
                print(f"  lapisan {i} {dW.shape}: rank untuk 90% energi = "
                      f"{layers_info[-1]['rank_for_90pct_energy']} (acak: "
                      f"{layers_info[-1]['rank_for_90pct_energy_random']})")

            truncated = []
            for r in self.cfg["ranks"]:
                approx = []
                for (w0, _), (wft, bft) in zip(W0, Wft):
                    U, s, Vt = np.linalg.svd(wft - w0, full_matrices=False)
                    k = min(r, len(s))
                    dW_r = (U[:, :k] * s[:k]) @ Vt[:k]  # aproksimasi rank k terbaik (Eckart-Young)
                    approx.append(((w0 + dW_r).astype(np.float32), bft))
                acc = MLP.from_weights(approx).accuracy(Xt, yt)
                truncated.append({"rank": r, "accuracy": acc})
                print(f"  W0 + Delta W terpotong rank {r:2d}: akurasi {acc:.4f}")
            out.append({"seed": seed, "layers": layers_info, "truncated": truncated})
        self._save("e3", {"per_seed": out})

    # ---------- E4: LoRA ----------
    def e4(self) -> None:
        print("\n=== E4: LoRA untuk berbagai rank ===")
        W0 = self._w0()
        X, y = self.tgt[0], self.tgt[1]
        out = []
        epochs = self.cfg["finetune_epochs"]
        for r in self.cfg["ranks"]:
            lr = self._pick_lr(lambda: MLP.lora_from_weights(W0, rank=r, seed=0), X, y, epochs,
                               f"LoRA rank {r}")
            for seed in self.seeds:
                print(f"\n[rank {r}, seed {seed}]")
                m = MLP.lora_from_weights(W0, rank=r, seed=seed)
                res = self._fit(m, X, y, epochs, lr, seed)
                res.update({"rank": r, "seed": seed})
                out.append(res)
        self._save("e4", {"runs": out})

    # ---------- E5: data sedikit ----------
    def e5(self) -> None:
        n = self.cfg["lowdata_n"]
        print(f"\n=== E5: hanya {n} contoh data target ===")
        W0 = self._w0()
        epochs = self.cfg["lowdata_epochs"]
        out = {"n": n, "full": [], "lora": []}
        # lr dipilih ulang karena data dan jumlah epoch berbeda dari E2/E4
        X0, y0 = data.subsample(self.tgt[0], self.tgt[1], n, seed=999)
        lr_full = self._pick_lr(lambda: MLP.from_weights(W0), X0, y0, epochs, "penuh, data sedikit")
        lr_lora = {r: self._pick_lr(lambda r=r: MLP.lora_from_weights(W0, rank=r, seed=0), X0, y0,
                                    epochs, f"LoRA rank {r}, data sedikit")
                   for r in self.cfg["lowdata_ranks"]}
        for seed in self.seeds:
            X, y = data.subsample(self.tgt[0], self.tgt[1], n, seed)
            print(f"\n[seed {seed}] fine-tuning penuh")
            out["full"].append(self._fit(MLP.from_weights(W0), X, y, epochs, lr_full, seed))
            for r in self.cfg["lowdata_ranks"]:
                print(f"[seed {seed}] LoRA rank {r}")
                res = self._fit(MLP.lora_from_weights(W0, rank=r, seed=seed), X, y,
                                epochs, lr_lora[r], seed)
                res.update({"rank": r, "seed": seed})
                out["lora"].append(res)
        self._save("e5", out)

    # ---------- ringkasan ----------
    def summary(self) -> None:
        print("\n=== Ringkasan ===")
        e2 = self._read("e2")
        e4 = self._read("e4")
        if e2:
            for key, label in [("scratch", "Latih dari nol"), ("output_only", "Output saja"),
                               ("full", "Fine-tuning penuh")]:
                accs = [r["accuracy"] for r in e2[key]]
                print(f"{label:22s} akurasi {np.mean(accs):.4f} \u00b1 {np.std(accs):.4f}  "
                      f"parameter dilatih {e2[key][0]['trainable_params']:,}")
        if e4:
            for r in self.cfg["ranks"]:
                runs = [x for x in e4["runs"] if x["rank"] == r]
                if runs:
                    accs = [x["accuracy"] for x in runs]
                    print(f"{'LoRA rank ' + str(r):22s} akurasi {np.mean(accs):.4f} \u00b1 "
                          f"{np.std(accs):.4f}  parameter dilatih {runs[0]['trainable_params']:,}")
        if e2 and e4:
            full = np.mean([r["accuracy"] for r in e2["full"]])
            for r in self.cfg["ranks"]:
                accs = [x["accuracy"] for x in e4["runs"] if x["rank"] == r]
                if accs and np.mean(accs) >= 0.95 * full:
                    print(f"\nRank terkecil yang mencapai 95% akurasi fine-tuning penuh: r = {r}")
                    break
            else:
                print("\nTidak ada rank yang mencapai 95% akurasi fine-tuning penuh.")

    def _read(self, name: str) -> dict | None:
        path = self.results_dir / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=["e1", "e2", "e3", "e4", "e5", "all", "summary"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--toy", action="store_true", help="dataset mini bawaan sklearn, untuk uji cepat")
    args = parser.parse_args()

    cfg = dict(CONFIG)
    tag = ""
    if args.toy:
        cfg.update(TOY_OVERRIDES)
        tag = "_toy"
    runner = Runner(cfg, args.seeds, tag)

    steps = ["e1", "e2", "e3", "e4", "e5"] if args.which == "all" else [args.which]
    for step in steps:
        if step != "summary":
            getattr(runner, step)()
    runner.summary()


if __name__ == "__main__":
    main()
