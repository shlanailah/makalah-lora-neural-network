# Penentuan Rank Minimum pada LoRA untuk Jaringan Saraf Tiruan Multilayer Perceptron

Program untuk makalah IF2123 Aljabar Linier dan Geometri, Sahla Nailah Salsabilla (13525134).

Sebuah MLP 784 → 256 → 128 → 10 dilatih dari nol dengan NumPy pada MNIST, lalu
diadaptasi ke Fashion-MNIST dengan tiga cara: fine-tuning penuh, lapisan output
saja, dan Low-Rank Adaptation (LoRA) untuk rank r = 1, 2, 4, 8, 16, 32. SVD
dipakai untuk menganalisis perubahan bobot ΔW = W_ft − W₀.

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python gradcheck.py                # 1. pastikan backpropagation benar (harus LULUS)
python experiments.py all --toy    # 2. uji cepat ~10 detik, tanpa internet
python experiments.py all --seeds 0 1 2   # 3. eksperimen asli
python plots.py                    # 4. grafik dan tabel untuk makalah
```

Langkah 3 mengunduh MNIST dan Fashion-MNIST dari OpenML sekali saja (sekitar
2 × 15 MB), lalu menyimpannya di `data/`. Dengan 3 seed, seluruh eksperimen
butuh sekitar 10–15 menit di CPU laptop. Kalau waktu mepet, pakai `--seeds 0`.

Satu eksperimen bisa dijalankan sendiri, misalnya `python experiments.py e4`,
asalkan eksperimen sebelumnya sudah pernah dijalankan (E2 butuh hasil E1,
E3 butuh hasil E2). `python experiments.py summary` mencetak ringkasan ulang.

## Isi folder

| File | Isi |
| --- | --- |
| `data.py` | Memuat MNIST dan Fashion-MNIST, nilai piksel dibagi 255 |
| `layers.py` | `Dense` dan `LoRADense`: forward dan backward, rumus gradien di docstring |
| `model.py` | MLP, ReLU, softmax + cross-entropy, simpan/muat bobot |
| `train.py` | Mini-batch SGD dengan momentum dan gradient clipping |
| `gradcheck.py` | Membandingkan gradien rumus dengan beda hingga |
| `experiments.py` | Eksperimen E1–E5 dan konfigurasinya (`CONFIG`) |
| `plots.py` | Gambar 1–4 dan `tabel_hasil.md` |

Hasil: `results/e1.json` … `e5.json`, bobot di `weights/`, grafik di `figures/`.

## Eksperimen

| # | Isi | Menjawab |
| --- | --- | --- |
| E1 | Latih MLP di MNIST, simpan bobot W₀ | Prasyarat |
| E2 | Fashion-MNIST: latih dari nol, lapisan output saja, fine-tuning penuh | Pembanding |
| E3 | SVD dari ΔW tiap lapisan, dibanding matriks acak bernorma sama; akurasi W₀ + ΔW terpotong rank r | RM 1 |
| E4 | LoRA pada ketiga lapisan untuk tiap r | RM 2 dan 3 |
| E5 | Fine-tuning penuh vs LoRA dengan hanya 1.000 data | Tambahan |

## Catatan metode (untuk Bab III)

- **LoRA:** W = W₀ + BA dengan W₀ beku, A ∈ ℝ^{r×n} diawali N(0, 1/n), B ∈ ℝ^{m×r}
  diawali nol sehingga model awal sama persis dengan W₀. Yang dilatih: A, B, bias.
  Gradien: ∂L/∂B = δ(Ax)ᵀ dan ∂L/∂A = (Bᵀδ)xᵀ.
- **Learning rate** tiap metode dan tiap rank dipilih dari {0,01; 0,02; 0,05}
  berdasarkan akurasi pada 10% data latih yang disisihkan sebagai data validasi,
  bukan data uji.
- **Gradient clipping** (norma maksimum 5) dipakai karena loss awal fine-tuning
  sangat besar: model MNIST yakin tetapi salah pada Fashion-MNIST, dan tanpa
  clipping LoRA kadang meledak sehingga semua neuron ReLU mati.
- **Pembanding acak di E3:** matriks Gaussian berukuran sama dengan ΔW, diskalakan
  ke norma Frobenius yang sama. Kalau spektrum ΔW turun jauh lebih cepat, ΔW
  memang berkonsentrasi di sedikit arah.
- `np.linalg.svd` dipakai untuk analisis; spesifikasi makalah tidak melarangnya.
