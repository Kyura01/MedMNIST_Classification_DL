# Reimplementasi MedMNIST v2 pada DermaMNIST

Tugas Besar **IF25-40401 Pembelajaran Mendalam**, Program Studi Teknik Informatika, Institut Teknologi Sumatera, Semester Ganjil 2026/2027. Kelompok **Yolo**.

Repositori ini mereproduksi baseline 2D dari paper *MedMNIST v2* (Yang et al., 2023) pada dataset **DermaMNIST**, lalu menjalankan empat sumbu eksperimen tambahan. Setiap anggota memegang satu bagian pipeline reproduksi dan satu sumbu eksperimen.

**Hasil singkat**
- **Reproduksi tercapai.** ResNet-18 (input 28) mendapat AUC **0,9151** dan ACC **0,7433** (rerata 3 seed). Paper melaporkan AUC 0,917 dan ACC 0,735, jadi capaiannya 99,79% untuk AUC dan 101,13% untuk ACC.
- **Augmentasi data adalah satu-satunya sumbu yang konsisten meningkatkan hasil.** Hasil terbaik didapat RandAugment dengan AUC **0,9298** dan ACC **0,7574**.
- **Optimizer, loss, dan arsitektur tidak memberi peningkatan yang konsisten.** Selisihnya terhadap baseline masih di dalam variasi antar seed. Masalah utama DermaMNIST adalah overfitting karena data latihnya sedikit.

---

## Anggota Kelompok

| No | Nama | NIM | Bagian reproduksi | Sumbu eksperimen | Laporan |
|---|---|---|---|---|---|
| 1 | Fanisa Aulia Safitri | 123140121 | Pra-pemrosesan data dan `DataLoader` (`src/dataset.py`) | Augmentasi data | [laporan_exp1.md](experiments/exp1_augmentasi/laporan_exp1.md) |
| 2 | Aprililianti | 123140041 | Loop pelatihan, scheduler, dan early stopping (`src/train.py`) | Optimizer dan LR scheduler | [laporan_exp2.md](experiments/exp2_optimizer/laporan_exp2.md) |
| 3 | Anisah Octa Rohila | 123140137 | Fungsi loss dan protokol evaluasi (`src/train.py`) | Loss dan regularisasi | [laporan_exp3.md](experiments/exp3_loss_reg/laporan_exp3.md) |
| 4 | Ahmad Ali Mukti | 123140155 | Definisi model ResNet (`src/models.py`) | Modifikasi arsitektur | [laporan_exp4.md](experiments/exp4_arsitektur/laporan_exp4.md) |

### Eksperimen yang dilakukan setiap anggota

Setiap variasi dijalankan dengan seed 0, 1, 2 (100 epoch), kecuali dropout yang baru 1 seed. Angka adalah rerata test AUC / ACC.

| Anggota | Eksperimen | Variasi yang diuji | Flag | Variasi terbaik (AUC / ACC) | Folder hasil |
|---|---|---|---|---|---|
| Fanisa Aulia Safitri | Exp 1: Augmentasi data | Tanpa augmentasi (baseline), flip horizontal + rotasi 15°, TrivialAugment, RandAugment | `--augment` | RandAugment (0,9298 / 0,7574) | [exp1_augmentasi](experiments/exp1_augmentasi/) |
| Aprililianti | Exp 2: Optimizer dan LR scheduler | Adam + MultiStepLR (baseline), Adam + Cosine, AdamW + Cosine, SGD Nesterov + Cosine | `--optimizer`, `--scheduler` | AdamW + Cosine (0,9148 / 0,7430) | [exp2_optimizer](experiments/exp2_optimizer/) |
| Anisah Octa Rohila | Exp 3: Loss dan regularisasi | Cross-entropy (baseline), label smoothing 0,1, focal loss, focal loss + balanced alpha, weight decay 1e-4, label smoothing + weight decay | `--loss`, `--label_smoothing`, `--focal_gamma`, `--focal_alpha`, `--weight_decay` | Weight decay 1e-4 (0,9135 / 0,7400) | [exp3_loss_reg](experiments/exp3_loss_reg/) |
| Ahmad Ali Mukti | Exp 4: Modifikasi arsitektur | ResNet-18 dari nol (baseline), pretrained ImageNet, Squeeze-and-Excitation, CBAM, dropout 0,5 | `--pretrained`, `--se`, `--cbam`, `--dropout` | Dropout 0,5, 1 seed (0,9225 / 0,7401) | [exp4_arsitektur](experiments/exp4_arsitektur/) |

---

## Paper Acuan

**Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023).** *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 10, 41. PDF tersedia di root repositori.

MedMNIST v2 tidak mengusulkan model baru. Paper ini menyusun **12 dataset 2D dan 6 dataset 3D** citra medis yang diseragamkan ke ukuran kecil (28×28 atau 28×28×28) seperti MNIST, lengkap dengan split resmi dan evaluator yang sama. Tujuannya menyediakan benchmark ringan yang bisa dipakai tanpa latar belakang medis. Paper lalu menguji beberapa baseline, yaitu ResNet-18/50 dan tiga AutoML, sebagai angka acuan.

### DermaMNIST

| Atribut | Nilai |
|---|---|
| Sumber | HAM10000 (Tschandl et al., 2018), citra dermatoskop lesi kulit berpigmen |
| Tugas | Klasifikasi multi-class, 7 kelas |
| Kelas | 0 actinic keratoses, 1 basal cell carcinoma, 2 benign keratosis, 3 dermatofibroma, 4 melanoma, 5 melanocytic nevi, 6 vascular lesions |
| Jumlah citra | 10.015 |
| Split resmi (7:1:2) | 7.007 train / 1.003 val / 2.005 test |
| Ukuran | 3×600×450 diubah menjadi **3×28×28** (RGB) |
| Catatan | Kelas tidak seimbang: melanocytic nevi sekitar 67% data latih |

### Pengaturan baseline paper

| Komponen | Nilai |
|---|---|
| Model | ResNet-18, input 28 (`conv1` 3×3 stride 1, tanpa maxpool) |
| Loss | Cross-entropy |
| Optimizer | Adam, learning rate 0,001 |
| Batch size / epoch | 128 / 100 |
| LR scheduler | Learning rate dikali 0,1 pada epoch 50 dan 75 |
| Pemilihan model | Checkpoint dengan **val AUC** tertinggi, lalu diuji sekali di test set |
| Metrik | AUC dan ACC, rerata minimal 3 kali percobaan |

### Tabel 3 paper untuk DermaMNIST

| Metode | AUC | ACC |
|---|---|---|
| **ResNet-18 (28)** (target reproduksi) | **0,917** | **0,735** |
| ResNet-18 (224) | 0,920 | 0,754 |
| ResNet-50 (28) | 0,913 | 0,735 |
| ResNet-50 (224) | 0,912 | 0,731 |
| auto-sklearn | 0,902 | 0,719 |
| AutoKeras | 0,915 | 0,749 |
| Google AutoML Vision | 0,914 | 0,768 |

**Kriteria tercapai:** hasil reproduksi minimal 95% dari angka paper, yaitu AUC ≥ 0,871 dan ACC ≥ 0,698. Angkanya dirata-rata dari seed 0, 1, dan 2.

---

## Hasil Reproduksi

| Run baseline | Test AUC | Test ACC | Capaian AUC | Capaian ACC | Status |
|---|---|---|---|---|---|
| `exp1_baseline` (acuan utama) | 0,9151 ± 0,0023 | 0,7433 ± 0,0055 | 99,79% | 101,13% | Tercapai |
| `exp2_baseline` | 0,9129 ± 0,0044 | 0,7483 ± 0,0090 | 99,56% | 101,81% | Tercapai |
| `exp3_baseline` | 0,9150 ± 0,0057 | 0,7453 ± 0,0013 | 99,78% | 101,40% | Tercapai |

Ketiga anggota menjalankan baseline secara terpisah, dan semuanya mencapai target. Val AUC terbaik baseline sudah tercapai di **epoch 9 sampai 12** dari 100 epoch, sementara train loss turun hingga mendekati nol. Ini tanda overfitting dini, dan menjadi dasar keempat sumbu eksperimen.

---

## Hasil Eksperimen

Aturan yang dipakai di semua eksperimen: **hanya satu faktor yang diubah**. Faktor lain sama dengan baseline, yaitu split resmi, seed 0, 1, 2, 100 epoch, dan test set yang hanya dipakai sekali di akhir. Nilai di tabel adalah rerata ± simpangan baku dari 3 seed. Δ dihitung terhadap baseline di sumbu yang sama.

### Eksperimen 1: Augmentasi Data (Fanisa Aulia Safitri)

Augmentasi hanya diterapkan pada data latih. Flag yang dipakai: `--augment`.

| Variasi | Test AUC | Test ACC | Δ AUC | Δ ACC | Status |
|---|---|---|---|---|---|
| Baseline (tanpa augmentasi) | 0,9151 ± 0,0023 | 0,7433 ± 0,0055 | - | - | Tercapai |
| Flip horizontal + rotasi 15° | 0,9267 ± 0,0008 | 0,7563 ± 0,0019 | +0,0116 | +0,0130 | Tercapai |
| TrivialAugment | 0,9262 ± 0,0018 | 0,7551 ± 0,0038 | +0,0112 | +0,0118 | Tercapai |
| **RandAugment** | **0,9298 ± 0,0045** | **0,7574 ± 0,0132** | **+0,0147** | **+0,0141** | Tercapai |

- **Temuan:** ketiga augmentasi menaikkan AUC dan ACC secara konsisten di semua seed. Titik overfitting juga mundur dari epoch 9–12 ke epoch 24–50.
- **Variasi terbaik:** RandAugment menghasilkan rerata tertinggi, sedangkan flip + rotasi paling stabil antar seed.

### Eksperimen 2: Optimizer dan LR Scheduler (Aprililianti)

Flag yang dipakai: `--optimizer` dan `--scheduler`.

| Variasi | Test AUC | Test ACC | Δ AUC | Δ ACC | Status |
|---|---|---|---|---|---|
| Baseline (Adam + MultiStepLR) | 0,9129 ± 0,0044 | 0,7483 ± 0,0090 | - | - | Tercapai |
| Adam + Cosine | 0,9142 ± 0,0038 | 0,7435 ± 0,0024 | +0,0012 | −0,0048 | Tercapai |
| AdamW (wd 1e-4) + Cosine | **0,9148 ± 0,0027** | 0,7430 ± 0,0089 | +0,0019 | −0,0053 | Tercapai |
| SGD Nesterov (lr 0,05, wd 5e-4) + Cosine | 0,9105 ± 0,0009 | 0,7388 ± 0,0106 | −0,0024 | −0,0095 | Tercapai |

- **Temuan:** cosine annealing sedikit menaikkan AUC dan menurunkan variasi antar seed, tetapi ACC turun sedikit.
- **SGD:** AUC-nya paling stabil (std 0,0009) dan konvergensinya lebih bertahap, dengan best epoch di 17–29.
- **Kesimpulan:** selisih semua variasi masih kecil dibanding variasi antar seed.

### Eksperimen 3: Loss dan Regularisasi (Anisah Octa Rohila)

Flag yang dipakai: `--loss`, `--label_smoothing`, `--focal_gamma`, `--focal_alpha`, dan `--weight_decay`.

| Variasi | Test AUC | Test ACC | Δ AUC | Δ ACC | Status |
|---|---|---|---|---|---|
| Baseline (cross-entropy) | 0,9150 ± 0,0057 | 0,7453 ± 0,0013 | - | - | Tercapai |
| Label smoothing 0,1 | 0,9080 ± 0,0049 | 0,7421 ± 0,0048 | −0,0070 | −0,0032 | Tercapai |
| Focal loss (γ = 2) | 0,9112 ± 0,0065 | 0,7360 ± 0,0080 | −0,0038 | −0,0093 | Tercapai |
| Focal loss + balanced alpha | 0,8961 ± 0,0020 | 0,6213 ± 0,0381 | −0,0188 | −0,1240 | **Belum** (ACC 84,53%) |
| Weight decay 1e-4 | 0,9135 ± 0,0050 | 0,7400 ± 0,0035 | −0,0015 | −0,0053 | Tercapai |
| Label smoothing + weight decay | 0,9116 ± 0,0016 | 0,7420 ± 0,0085 | −0,0034 | −0,0033 | Tercapai |

- **Temuan:** tanpa augmentasi, tidak ada variasi loss atau regularisasi yang mengungguli baseline.
- **Variasi terbaik:** weight decay paling dekat dengan baseline. Kombinasi label smoothing dan weight decay paling stabil (std AUC 0,0016).
- **Focal loss + balanced alpha:** satu-satunya variasi yang belum mencapai target ACC. Bobot kelas yang ekstrem (rasio sekitar 58×) menggeser prediksi ke kelas minoritas, sehingga ACC turun tajam.

### Eksperimen 4: Modifikasi Arsitektur (Ahmad Ali Mukti)

Flag yang dipakai: `--pretrained`, `--se`, `--cbam`, dan `--dropout`. Baseline memakai `exp1_baseline` karena pengaturannya identik.

| Variasi | Seed | Test AUC | Test ACC | Δ AUC | Δ ACC | Status |
|---|---|---|---|---|---|---|
| Baseline (ResNet-18 dari nol) | 3 | 0,9151 ± 0,0023 | 0,7433 ± 0,0055 | - | - | Tercapai |
| Pretrained ImageNet (`layer1` sampai `layer4`) | 3 | 0,9141 ± 0,0081 | **0,7491 ± 0,0136** | −0,0009 | +0,0058 | Tercapai |
| Squeeze-and-Excitation | 3 | 0,9143 ± 0,0025 | 0,7455 ± 0,0076 | −0,0008 | +0,0022 | Tercapai |
| CBAM | 3 | 0,9120 ± 0,0072 | 0,7254 ± 0,0371 | −0,0031 | −0,0180 | Tercapai |
| Dropout 0,5 sebelum `linear` | 1 | **0,9225** | 0,7401 | +0,0074 | −0,0032 | Tercapai |

- **Temuan:** pretrained, SE, dan CBAM tidak memberi peningkatan yang konsisten. Arah selisihnya berganti antar seed.
- **SE dan CBAM:** keduanya justru mencapai puncak val AUC lebih cepat (epoch 2–7), artinya model overfitting lebih cepat.
- **Dropout:** sinyalnya paling positif, tetapi baru diuji dengan 1 seed.

### Ringkasan Lintas Eksperimen

| Sumbu | Variasi terbaik | Test AUC | Test ACC | Konsisten naik? |
|---|---|---|---|---|
| Augmentasi data | RandAugment | **0,9298** | **0,7574** | Ya, di semua variasi dan seed |
| Optimizer dan scheduler | AdamW + Cosine | 0,9148 | 0,7430 | Tidak |
| Loss dan regularisasi | Weight decay 1e-4 | 0,9135 | 0,7400 | Tidak |
| Arsitektur | Dropout 0,5 (1 seed) | 0,9225 | 0,7401 | Belum diuji 3 seed |

Pada DermaMNIST, **menambah keragaman data jauh lebih efektif daripada mengubah optimizer, loss, atau arsitektur model**. Baseline sudah menghafal 7.007 citra latih sebelum epoch 50. Hanya augmentasi yang benar-benar menunda overfitting.

---

## Struktur Repositori

```
.
├── README.md
├── PAPER_TO_CODE.md                 # peta bagian paper ke baris kode
├── MedMNIST v2- A large-scale lightweight benchmark.pdf
├── src/
│   ├── train.py                     # pelatihan, evaluasi, flag eksperimen, pencatatan results.csv
│   ├── dataset.py                   # split resmi, transformasi, augmentasi, DataLoader (Fanisa Aulia Safitri)
│   ├── models.py                    # ResNet-18/50 versi 28x28, SE, CBAM, dropout, bobot ImageNet (Ahmad Ali Mukti)
│   ├── aggregate.py                 # rerata ± std per eksperimen dan capaian terhadap Tabel 3 paper
│   ├── MedMNIST_Tubes_Colab.ipynb   # notebook reproduksi baseline
│   └── README.md                    # salinan PAPER_TO_CODE.md
└── experiments/
    ├── exp1_augmentasi/             # Fanisa Aulia Safitri
    ├── exp2_optimizer/              # Aprililianti
    ├── exp3_loss_reg/               # Anisah Octa Rohila
    └── exp4_arsitektur/             # Ahmad Ali Mukti
        ├── laporan_expN.md          # laporan dan analisis
        ├── hasil_expN_per_seed.csv  # hasil tiap run
        ├── hasil_expN_3seed.csv     # rerata ± std 3 seed
        └── run_expN_colab.ipynb     # notebook Colab ter-eksekusi
```

Output pelatihan (`output/`) tidak ikut di-commit. Setiap run menulis `config.json`, `history.csv`, `best_model.pth`, dan log ke `output/<data_flag>/<run>_<timestamp>/`, lalu menambahkan satu baris ke `output/results.csv`.

---

## Cara Menjalankan

Pelatihan sebaiknya dijalankan di GPU (kelompok memakai Google Colab T4, sekitar 10 sampai 13 menit per run 100 epoch). Jalankan dari root repositori.

```bash
pip install medmnist torch torchvision pandas tqdm

# Baseline paper (ResNet-18, input 28), satu seed
python src/train.py --data_flag dermamnist --download --as_rgb --seed 0 --exp baseline

# Contoh satu variasi per sumbu
python src/train.py --data_flag dermamnist --download --as_rgb --seed 0 --augment randaugment --exp exp1_randaugment
python src/train.py --data_flag dermamnist --download --as_rgb --seed 0 --optimizer adamw --weight_decay 1e-4 --scheduler cosine --exp exp2_adamw_cosine
python src/train.py --data_flag dermamnist --download --as_rgb --seed 0 --loss label_smoothing --label_smoothing 0.1 --exp exp3_label_smoothing
python src/train.py --data_flag dermamnist --download --as_rgb --seed 0 --se --exp exp4_se

# Rerata ± std dan capaian terhadap paper
python src/aggregate.py --results ./output/results.csv --save ./output/summary.csv
```

Tanpa flag eksperimen, `train.py` menjalankan pengaturan baseline paper. Perintah lengkap untuk setiap variasi dan seed ada di laporan masing-masing eksperimen, dan notebook Colab tiap anggota dapat dijalankan langsung.

---

## Referensi

- Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Kode resmi MedMNIST: <https://github.com/MedMNIST/experiments>
