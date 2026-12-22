| Metode | Parameter dilatih | Akurasi uji (%) |
| --- | --- | --- |
| Latih dari nol | 235,146 | 87.40 ± 0.29 |
| Lapisan output saja | 1,290 | 78.80 ± 0.15 |
| Fine-tuning penuh | 235,146 | 86.87 ± 0.26 |
| LoRA r = 1 | 1,956 | 77.02 ± 0.55 |
| LoRA r = 2 | 3,518 | 80.95 ± 0.80 |
| LoRA r = 4 | 6,642 | 84.00 ± 0.24 |
| LoRA r = 8 | 12,890 | 85.12 ± 0.43 |
| LoRA r = 16 | 24,558 | 86.19 ± 0.22 |
| LoRA r = 32 | 47,342 | 86.05 ± 0.45 |

Data sedikit (n = 1000):

| Metode | Akurasi uji (%) |
| --- | --- |
| Fine-tuning penuh | 78.99 ± 0.49 |
| LoRA r = 4 | 75.08 ± 0.42 |
| LoRA r = 8 | 75.66 ± 0.99 |
