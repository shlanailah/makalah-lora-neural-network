"""Membuat grafik makalah dari results/*.json.

    python plots.py          # hasil eksperimen asli -> figures/
    python plots.py --toy    # hasil uji cepat      -> figures_toy/
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",          # cocok dengan makalah Times New Roman
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

COLOR_MAIN = "#2a6fb0"
COLOR_ALT = "#d1792b"
COLOR_REF = "#555555"


def read(results: Path, name: str) -> dict | None:
    path = results / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fig_spectrum(e3: dict, out: Path) -> None:
    """Gambar 1: spektrum nilai singular Delta W vs matriks acak (rata-rata semua seed)."""
    seeds = e3["per_seed"]
    n_layers = len(seeds[0]["layers"])
    fig, axes = plt.subplots(1, n_layers, figsize=(7.2, 2.5))
    for i, ax in enumerate(axes):
        s = np.mean([sd["layers"][i]["singular_values"] for sd in seeds], axis=0)
        s_rand = np.mean([sd["layers"][i]["singular_values_random"] for sd in seeds], axis=0)
        k = np.arange(1, len(s) + 1)
        ax.semilogy(k, s, color=COLOR_MAIN, label="\u0394W fine-tuning")
        ax.semilogy(k, s_rand, color=COLOR_ALT, linestyle="--", label="acak, norma sama")
        # nilai singular ~0 (efek pembulatan) tidak informatif; potong sumbu y
        ax.set_ylim(bottom=max(s.max(), s_rand.max()) * 1e-4)
        m, n = seeds[0]["layers"][i]["shape"]
        ax.set_title(f"Lapisan {i + 1} ({m}\u00d7{n})", fontsize=9)
        ax.set_xlabel("indeks nilai singular")
    axes[0].set_ylabel("nilai singular (log)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gambar1_spektrum_nilai_singular.png", dpi=200)
    plt.close(fig)


def fig_energy(e3: dict, out: Path) -> None:
    """Gambar 2: rasio energi kumulatif terhadap rank."""
    layers = e3["per_seed"][0]["layers"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    styles = ["-", "--", ":"]
    for info, style in zip(layers, styles):
        energy = np.array(info["energy"])
        r = np.arange(1, len(energy) + 1)
        ax.plot(r, energy * 100, style, color=COLOR_MAIN, label=f"Lapisan {info['layer'] + 1}")
    ax.axhline(90, color=COLOR_REF, linewidth=0.8, linestyle=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("rank r")
    ax.set_ylabel("energi tertangkap (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "gambar2_rasio_energi.png")
    plt.close(fig)


def fig_accuracy_vs_rank(e2: dict, e3: dict | None, e4: dict, out: Path) -> None:
    """Gambar 3: akurasi terhadap rank, dengan garis acuan fine-tuning penuh dan output saja."""
    ranks = sorted({run["rank"] for run in e4["runs"]})
    mean = [np.mean([x["accuracy"] for x in e4["runs"] if x["rank"] == r]) for r in ranks]
    std = [np.std([x["accuracy"] for x in e4["runs"] if x["rank"] == r]) for r in ranks]

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.errorbar(ranks, np.array(mean) * 100, yerr=np.array(std) * 100, marker="o", markersize=3,
                capsize=2, color=COLOR_MAIN, label="LoRA (dilatih)")
    if e3:
        cut = {r: [c["accuracy"] * 100 for sd in e3["per_seed"] for c in sd["truncated"] if c["rank"] == r]
               for r in ranks}
        ax.errorbar(ranks, [np.mean(cut[r]) for r in ranks], yerr=[np.std(cut[r]) for r in ranks],
                    marker="s", markersize=3, capsize=2, linestyle="--", color=COLOR_ALT,
                    label="\u0394W penuh dipotong (SVD)")
    full = np.mean([x["accuracy"] for x in e2["full"]]) * 100
    head = np.mean([x["accuracy"] for x in e2["output_only"]]) * 100
    ax.axhline(full, color=COLOR_REF, linewidth=0.9, label="fine-tuning penuh")
    ax.axhline(0.95 * full, color=COLOR_REF, linewidth=0.8, linestyle="-.", label="95% fine-tuning penuh")
    ax.axhline(head, color=COLOR_REF, linewidth=0.9, linestyle=":", label="lapisan output saja")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("rank r")
    ax.set_ylabel("akurasi uji (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "gambar3_akurasi_vs_rank.png", dpi=200)
    plt.close(fig)


def fig_params_vs_accuracy(e2: dict, e4: dict, out: Path) -> None:
    """Gambar 4: trade-off parameter dilatih vs akurasi (sumbu x log)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ranks = sorted({run["rank"] for run in e4["runs"]})
    xs = [next(x["trainable_params"] for x in e4["runs"] if x["rank"] == r) for r in ranks]
    ys = [np.mean([x["accuracy"] for x in e4["runs"] if x["rank"] == r]) * 100 for r in ranks]
    ax.plot(xs, ys, marker="o", markersize=3, color=COLOR_MAIN, label="LoRA")
    for x, y, r in zip(xs, ys, ranks):
        ax.annotate(f"r={r}", (x, y), textcoords="offset points", xytext=(3, 4), fontsize=6)
    for key, label, marker in [("full", "fine-tuning penuh", "s"), ("output_only", "output saja", "^"),
                               ("scratch", "latih dari nol", "x")]:
        ax.plot(e2[key][0]["trainable_params"], np.mean([x["accuracy"] for x in e2[key]]) * 100,
                marker=marker, color=COLOR_REF, linestyle="none", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("jumlah parameter dilatih (skala log)")
    ax.set_ylabel("akurasi uji (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "gambar4_parameter_vs_akurasi.png")
    plt.close(fig)


def table_markdown(e2: dict, e4: dict, e5: dict | None) -> str:
    """Tabel ringkas untuk disalin ke makalah."""
    rows = ["| Metode | Parameter dilatih | Akurasi uji (%) |", "| --- | --- | --- |"]
    for key, label in [("scratch", "Latih dari nol"), ("output_only", "Lapisan output saja"),
                       ("full", "Fine-tuning penuh")]:
        accs = np.array([x["accuracy"] for x in e2[key]]) * 100
        rows.append(f"| {label} | {e2[key][0]['trainable_params']:,} | {accs.mean():.2f} \u00b1 {accs.std():.2f} |")
    for r in sorted({x["rank"] for x in e4["runs"]}):
        runs = [x for x in e4["runs"] if x["rank"] == r]
        accs = np.array([x["accuracy"] for x in runs]) * 100
        rows.append(f"| LoRA r = {r} | {runs[0]['trainable_params']:,} | {accs.mean():.2f} \u00b1 {accs.std():.2f} |")
    text = "\n".join(rows)
    if e5:
        text += f"\n\nData sedikit (n = {e5['n']}):\n\n| Metode | Akurasi uji (%) |\n| --- | --- |\n"
        accs = np.array([x["accuracy"] for x in e5["full"]]) * 100
        text += f"| Fine-tuning penuh | {accs.mean():.2f} \u00b1 {accs.std():.2f} |\n"
        for r in sorted({x["rank"] for x in e5["lora"]}):
            accs = np.array([x["accuracy"] for x in e5["lora"] if x["rank"] == r]) * 100
            text += f"| LoRA r = {r} | {accs.mean():.2f} \u00b1 {accs.std():.2f} |\n"
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()
    tag = "_toy" if args.toy else ""
    results = ROOT / f"results{tag}"
    out = ROOT / f"figures{tag}"
    out.mkdir(exist_ok=True)

    e2, e3, e4, e5 = (read(results, n) for n in ("e2", "e3", "e4", "e5"))
    if e3:
        fig_spectrum(e3, out)
        fig_energy(e3, out)
    if e2 and e4:
        fig_accuracy_vs_rank(e2, e3, e4, out)
        fig_params_vs_accuracy(e2, e4, out)
        table = table_markdown(e2, e4, e5)
        (out / "tabel_hasil.md").write_text(table)
        print(table)
    print(f"\nGrafik tersimpan di {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
