# Laporan Eksperimen Anggota 3 — Fungsi Loss & Regularisasi

- **Peran**: Anggota 3 (Fungsi loss, penanganan *class imbalance*, dan regularisasi *weight decay*)
- **Branch**: `exp3-loss-reg`
- **Modul Utama**: [`src/train.py`](../../src/train.py)
- **Dataset**: DermaMNIST (HAM10000, 7 kelas lesi kulit, input `3 x 28 x 28`, split resmi: `7.007` train / `1.003` val / `2.005` test)
- **Model & Target Paper**: ResNet-18 (`28x28`) — Paper *MedMNIST v2* Tabel 3 (Yang et al., 2023) & Tabel 1 (Abhishek et al., 2025): **AUC = 0.917**, **ACC = 0.735** (ambang minimal 95%: `AUC >= 0.871`, `ACC >= 0.698`)

---

## 1. Implementasi Bagian Eksperimen (`src/train.py`)

Perubahan pada [`src/train.py`](../../src/train.py) diisolasi pada komponen kriteria *loss*, pencatatan metrik, dan argumen CLI Anggota 3 tanpa mengubah [`src/dataset.py`](../../src/dataset.py), [`src/models.py`](../../src/models.py), maupun fungsi `build_optimizer()` / `build_scheduler()` (bagian Anggota 2) agar minim potensi *merge conflict* dan **100% mempertahankan perilaku baseline**:

1. **Aturan Emas (`--loss ce` sebagai default)**:
   - Menjalankan `python src/train.py` tanpa argumen tambahan tetap menghasilkan `nn.CrossEntropyLoss(weight=None, label_smoothing=0.0)` dengan `weight_decay=0.0` (identik dengan baseline paper).
   - Argumen `--label_smoothing` memiliki default `0.1`, tetapi **hanya aktif ketika `--loss label_smoothing` dipilih**, sehingga tidak memengaruhi baseline `ce`.
2. **Kelas `FocalLoss` Multi-Class Stabil Numerik (`--loss focal`)**:
   - Mengimplementasikan Focal Loss (Lin et al., 2017) untuk klasifikasi multi-class dengan logits $(N, C)$ dan label $(N,)$ atau $(N, 1)$:
     $$\mathcal{L}_{\text{FL}}(z_i, y_i) = -\alpha_{y_i} (1 - p_{t,i})^{\gamma} \log(p_{t,i})$$
   - Memakai `F.log_softmax(logits, dim=-1)` (*log-sum-exp trick*) untuk menghitung $\log(p_{t,i})$ dan $p_{t,i} = \exp(\log p_{t,i})$ agar aman dari `log(0)` (`NaN`/`Inf`), lalu mengalikan bobot kelas $\alpha_{y_i}$ bila diaktifkan.
3. **Penanganan *Class Imbalance* (`--focal_alpha balanced` & `compute_class_weights`)**:
   - Helper `compute_class_weights()` menghitung bobot *inverse class frequency* $w_c = \frac{N}{C \cdot N_c}$ dari split `train` resmi (`7.007` sampel, 7 kelas).
   - Pada DermaMNIST, kelas mayoritas (kelas 5 / *melanocytic nevi*) mendominasi ~67% data latih (`w_5 ≈ 0.213`), sedangkan kelas minoritas ekstrem seperti kelas 3 (*dermatofibroma*) dan kelas 6 (*vascular lesions*) memperoleh bobot hingga `w_3 ≈ 12.512` dan `w_6 ≈ 10.111` (rasio bobot ~58,7x).
4. **Regularisasi *Weight Decay* (`--weight_decay`) & Logging Metrik**:
   - Nilai `--weight_decay` (default `0.0`) diteruskan ke `build_optimizer()` (`Adam`, `AdamW`, atau `SGD`).
   - Konfigurasi `loss`, `weight_decay`, `label_smoothing` efektif, `focal_gamma`, dan `focal_alpha` dicatat ke stdout, `dermamnist_log.txt`, `config.json`, serta `./output/results.csv` agar dapat langsung dirangkum oleh [`src/aggregate.py`](../../src/aggregate.py).

---

## 2. Sumbu Eksperimen: Loss & Regularisasi

Seluruh variasi dijalankan di atas pengaturan baseline identik (ResNet-18 `28x28`, 3 kanal `--as_rgb`, `--augment none`, optimizer `adam` `lr=0.001`, scheduler `multistep` `[50, 75]`, 100 epoch, batch size 128, seed `[0, 1, 2]`):

| Variasi | Flag CLI | Mekanisme Teknis | Hipotesis pada DermaMNIST |
|---|---|---|---|
| Baseline | `--loss ce --weight_decay 0.0` (default) | Cross-Entropy standar tanpa regularisasi L2 | Acuan reproduksi paper (`AUC ~0.917`, `ACC ~0.735`). |
| Variasi 1: Label Smoothing | `--loss label_smoothing --label_smoothing 0.1` | Target lunak $(1-\epsilon)y + \epsilon/C$ | Mengurangi *overconfidence* logit dan menunda *overfitting* pada data latih `28x28`. |
| Variasi 2: Focal Loss Standar | `--loss focal --focal_gamma 2.0` | Faktor modulasi $(1-p_t)^2$ tanpa bobot kelas | Menurunkan kontribusi sampel mudah (mayoritas `nv`) agar gradien berfokus pada sampel sulit/perbatasan kelas. |
| Variasi 3: Focal Loss + Balanced Alpha | `--loss focal --focal_gamma 2.0 --focal_alpha balanced` | Focal Loss + *inverse class frequency* $N/(C \cdot N_c)$ | Mengangkat sensitivitas kelas minoritas ekstrem, namun berisiko menurunkan ACC keseluruhan akibat pergeseran batas keputusan kelas mayoritas. |
| Variasi 4: Weight Decay | `--loss ce --weight_decay 1e-4` | Penalti L2 (`1e-4`) pada parameter optimizer Adam | Mengendalikan norm bobot ResNet-18 (`11,17M` parameter) agar generalisasi lebih terjaga. |
| Variasi 5: Kombinasi LS + Weight Decay | `--loss label_smoothing --label_smoothing 0.1 --weight_decay 1e-4` | Gabungan target lunak (LS) + penalti L2 (`1e-4`) | Menguji sinergi kalibrasi probabilitas dan regularisasi bobot terhadap AUC, ACC, dan stabilitas antar seed. |

---

## 3. Cara Menjalankan Eksperimen

Gunakan notebook [`run_exp3_colab.ipynb`](./run_exp3_colab.ipynb) atau jalankan perintah berikut dari root repositori pada branch `exp3-loss-reg` (pada GPU lokal RTX 4050 dengan `--num_workers 0` pada Windows memakan waktu ~9 menit/run):

```bash
# 1. Baseline (CE standar, weight_decay 0.0)
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --loss ce --weight_decay 0.0 --exp exp3_baseline --run exp3_baseline_seed${s}
done

# 2. Variasi 1: Label Smoothing (0.1)
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --loss label_smoothing --label_smoothing 0.1 --exp exp3_label_smoothing --run exp3_label_smoothing_seed${s}
done

# 3. Variasi 2: Focal Loss standar (gamma=2.0)
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --loss focal --focal_gamma 2.0 --exp exp3_focal --run exp3_focal_seed${s}
done

# 4. Variasi 3: Focal Loss + Balanced Alpha
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --loss focal --focal_gamma 2.0 --focal_alpha balanced --exp exp3_focal_balanced --run exp3_focal_balanced_seed${s}
done

# 5. Variasi 4: Weight Decay (1e-4)
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --loss ce --weight_decay 1e-4 --exp exp3_weight_decay --run exp3_weight_decay_seed${s}
done

# 6. Variasi 5: Kombinasi Label Smoothing + Weight Decay
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --loss label_smoothing --label_smoothing 0.1 --weight_decay 1e-4 --exp exp3_ls_wd --run exp3_ls_wd_seed${s}
done

# 7. Rekap rata-rata ± simpangan baku 3 seed
python src/aggregate.py --results ./output/results.csv --save experiments/exp3_loss_reg/hasil_exp3_3seed.csv
```

---

## 4. Hasil Eksperimen (3 Seed: `0, 1, 2`, 100 Epoch)

Sumber data: [`hasil_exp3_3seed.csv`](./hasil_exp3_3seed.csv) dan rincian 18 run di [`hasil_exp3_per_seed.csv`](./hasil_exp3_per_seed.csv) (ResNet-18, input `3 x 28 x 28`, 100 epoch, DermaMNIST, dieksekusi di GPU CUDA RTX 4050).

### Rekap Rerata ± Simpangan Baku (3 Seed)

| Eksperimen | Konfigurasi Loss & Reg | Test AUC (Mean ± Std) | Test ACC (Mean ± Std) | Capaian AUC vs Paper (`0.917`) | Capaian ACC vs Paper (`0.735`) | Status |
|---|---|---:|---:|---:|---:|---|
| `exp3_baseline` | `ce`, `wd=0.0` (default) | **`0.9150 ± 0.0057`** | **`0.7453 ± 0.0013`** | `99.78%` (`0.9150 / 0.917`) | `101.40%` (`0.7453 / 0.735`) | **Tercapai** |
| `exp3_weight_decay` | `ce`, `wd=1e-4` | `0.9135 ± 0.0050` | `0.7400 ± 0.0035` | `99.62%` (`-0.0015` vs baseline) | `100.68%` (`-0.0053` vs baseline) | **Tercapai** |
| `exp3_ls_wd` | `label_smoothing=0.1`, `wd=1e-4` | `0.9116 ± 0.0016` | `0.7420 ± 0.0085` | `99.41%` (`std AUC` terkecil) | `100.95%` (`-0.0033` vs baseline) | **Tercapai** |
| `exp3_focal` | `focal (gamma=2.0, alpha=none)`, `wd=0.0` | `0.9112 ± 0.0065` | `0.7360 ± 0.0080` | `99.37%` (`-0.0038` vs baseline) | `100.14%` (`-0.0093` vs baseline) | **Tercapai** |
| `exp3_label_smoothing` | `label_smoothing=0.1`, `wd=0.0` | `0.9080 ± 0.0049` | `0.7421 ± 0.0048` | `99.02%` (`-0.0070` vs baseline) | `100.97%` (`-0.0032` vs baseline) | **Tercapai** |
| `exp3_focal_balanced` | `focal (gamma=2.0, alpha=balanced)`, `wd=0.0` | `0.8961 ± 0.0020` | `0.6213 ± 0.0381` | `97.73%` (`-0.0189` vs baseline) | `84.53%` (`-0.1240` vs baseline) | **Belum** |

### Ringkasan Per Seed (`hasil_exp3_per_seed.csv`)

| Run | Seed | Best Epoch | Val AUC | Val ACC | Test AUC | Test ACC |
|---|---:|---:|---:|---:|---:|---:|
| `exp3_baseline_seed0` | 0 | 9 | 0.9244 | 0.7677 | 0.9116 | 0.7451 |
| `exp3_baseline_seed1` | 1 | 9 | 0.9251 | 0.7547 | 0.9216 | 0.7466 |
| `exp3_baseline_seed2` | 2 | 12 | 0.9217 | 0.7597 | 0.9117 | 0.7441 |
| `exp3_label_smoothing_seed0` | 0 | 13 | 0.9172 | 0.7507 | 0.9073 | 0.7441 |
| `exp3_label_smoothing_seed1` | 1 | 9 | 0.9289 | 0.7587 | 0.9132 | 0.7456 |
| `exp3_label_smoothing_seed2` | 2 | 7 | 0.9122 | 0.7398 | 0.9034 | 0.7367 |
| `exp3_focal_seed0` | 0 | 9 | 0.9238 | 0.7527 | 0.9043 | 0.7302 |
| `exp3_focal_seed1` | 1 | 9 | 0.9238 | 0.7368 | 0.9123 | 0.7327 |
| `exp3_focal_seed2` | 2 | 12 | 0.9194 | 0.7657 | 0.9171 | 0.7451 |
| `exp3_focal_balanced_seed0` | 0 | 21 | 0.9063 | 0.6062 | 0.8952 | 0.6145 |
| `exp3_focal_balanced_seed1` | 1 | 29 | 0.9020 | 0.6780 | 0.8984 | 0.6623 |
| `exp3_focal_balanced_seed2` | 2 | 15 | 0.8974 | 0.5633 | 0.8949 | 0.5870 |
| `exp3_weight_decay_seed0` | 0 | 9 | 0.9252 | 0.7547 | 0.9080 | 0.7367 |
| `exp3_weight_decay_seed1` | 1 | 9 | 0.9219 | 0.7458 | 0.9177 | 0.7436 |
| `exp3_weight_decay_seed2` | 2 | 15 | 0.9219 | 0.7587 | 0.9149 | 0.7397 |
| `exp3_ls_wd_seed0` | 0 | 6 | 0.9115 | 0.7448 | 0.9120 | 0.7322 |
| `exp3_ls_wd_seed1` | 1 | 8 | 0.9271 | 0.7647 | 0.9129 | **0.7476** |
| `exp3_ls_wd_seed2` | 2 | 12 | 0.9149 | 0.7667 | 0.9098 | 0.7461 |

---

## 5. Analisis Hasil Eksperimen & Pembahasan Teknis

1. **Validasi Reproduksi Baseline (`exp3_baseline`)**:
   - Baseline tanpa modifikasi loss/regularisasi (`--loss ce --weight_decay 0.0`) memperoleh **Test AUC `0.9150 ± 0.0057` (`99,78%` dari paper `0.917`)** dan **Test ACC `0.7453 ± 0.0013` (`101,40%` dari paper `0.735`)**, dengan `best_epoch` konsisten pada epoch **9, 9, dan 12** (identik dengan `exp1_baseline` yang meraih AUC `0.9151 ± 0.0023` dan ACC `0.7433 ± 0.0055` pada `best_epoch` 9, 9, 12). Ini memvalidasi bahwa **Aturan Emas** di `src/train.py` tetap mereproduksi baseline paper secara akurat.

2. **Mengapa 5 Konfigurasi Lulus Target Paper (`Tercapai`), Namun Perubahan Loss/Regularisasi Tunggal (Tanpa Augmentasi) Tidak Mengalahkan Rerata Baseline?**:
   - Semua variasi non-balanced (`exp3_weight_decay`, `exp3_ls_wd`, `exp3_focal`, `exp3_label_smoothing`) tetap **lolos target paper (`> 99%` AUC paper dan `> 100%` ACC paper)**, tetapi reratanya berada tipis di bawah `exp3_baseline` (`AUC 0.9150`, `ACC 0.7453`).
   - Fenomena ini dapat dijelaskan melalui dua temuan penting dari paper **Abhishek, Jain, & Hamarneh (2025)** (*Scientific Data*, 12:196):
     1. **Keterbatasan informasi morfologi di resolusi `28x28` & *data leakage* DermaMNIST**: Paper tersebut membuktikan bahwa resolusi `28x28` mengaburkan struktur dermatoskopik halus dibanding citra asal HAM10000 (`600x450`), sekaligus menemukan bahwa **1.006 dari 7.470 lesi unik (~13,47%) di DermaMNIST mengalami *data leakage* lintas partisi** (`886` citra overlap train–test, `440` train–val, `128` val–test, dan `51` di ketiganya). Tanpa augmentasi data (`--augment none`), Cross-Entropy standar sudah mencapai titik optimalnya di **epoch 9–12** dengan memanfaatkan kecocokan langsung antar fitur citra yang berdekatan.
     2. **Efek regularisasi murni tanpa augmentasi**: Berbeda dengan augmentasi (`exp1`) yang menambah variasi citra dan mendorong `best_epoch` ke epoch 24–50, regularisasi loss/bobot tanpa augmentasi cenderung memperhalus batas keputusan atau membatasi norm bobot di atas `7.007` sampel yang sama, sehingga mengurangi sedikit ketajaman prediksi pada distribusi test DermaMNIST.

3. **Perbandingan Mendalam Antar Variasi Eksperimen**:
   - **Weight Decay (`exp3_weight_decay`, `wd=1e-4`)**: Menjadi variasi dengan **Test AUC terbaik setelah baseline (`0.9135 ± 0.0050`, hanya selisih `-0.0015`)** dan ACC stabil (`0.7400 ± 0.0035`), dengan `best_epoch` sedikit bergeser ke epoch 9–15. Penalti L2 $10^{-4}$ cukup ringan untuk menahan pertumbuhan bobot berlebih tanpa mengganggu pemisahan kelas minoritas.
   - **Label Smoothing (`exp3_label_smoothing`, `ls=0.1`)**: Mencatat **Test ACC rata-rata tertinggi di antara variasi non-baseline (`0.7421 ± 0.0048`)**, masih melampaui target paper `0.735`. Namun Test AUC turun ke `0.9080` (`-0.0070`), karena target lunak ($1-\epsilon=0.9$ pada kelas benar dan $\epsilon/7 \approx 0.0143$ pada semua kelas lain) meredam keyakinan logit sehingga pemeringkatan probabilitas (*ranking* ROC-AUC) pada kelas minoritas menjadi kurang tajam.
   - **Kombinasi Label Smoothing + Weight Decay (`exp3_ls_wd`)**: Menunjukkan sinergi positif dibandingkan `label_smoothing` tunggal: **Test AUC naik dari `0.9080` menjadi `0.9116` sekaligus mencatat simpangan baku AUC paling stabil di seluruh eksperimen (`std AUC = 0.0016`)**, serta tetap mempertahankan **ACC tinggi (`0.7420`)** — dengan `exp3_ls_wd_seed1` meraih `test_acc = 0.7476` (tertinggi di seluruh run non-baseline).
   - **Focal Loss Standar (`exp3_focal`, `gamma=2.0, alpha=none`)**: Meraih **AUC `0.9112 ± 0.0065`** dan **ACC `0.7360 ± 0.0080`** (lolos target paper `0.735`, dengan `seed 2` mencapai `test_auc = 0.9171` dan `test_acc = 0.7451`). Faktor modulasi $(1-p_t)^2$ menekan gradien dari sampel yang mudah dikenali, namun juga memperkecil skala gradien pada awal pelatihan dengan `lr=0.001` konstan sehingga menghasilkan varians antar seed lebih besar (`std AUC = 0.0065`).

4. **Analisis Penyebab `exp3_focal_balanced` Di Bawah Target (`Belum`, ACC `0.6213 ± 0.0381`)**:
   - Variasi `exp3_focal_balanced` mengalami penurunan **Test ACC sebesar `-12,40%` poin terhadap baseline** (`0.6213` vs `0.7453`, capaian `84,53%` dari paper `0.735`) dengan varians sangat lebar (`std ACC = 0.0381`; rentang `0.5870–0.6623`) dan `best_epoch` melambat ke **epoch 15–29**.
   - **Penyebab matematis pada *class imbalance* DermaMNIST**:
     - Kelas mayoritas (`nv`, kelas 5) menyumbang ~67% dari 7.007 citra latih (`w_5 = 0.213`), sementara kelas langka (`df` kelas 3 dan `vasc` kelas 6) memperoleh bobot `w_3 = 12.512` dan `w_6 = 10.111` (**rasio penalti ~58,7x**).
     - Mengalikan bobot ekstrem tersebut dengan faktor $(1-p_t)^2$ memaksa model menggeser batas keputusan jauh ke arah kelas minoritas, sehingga banyak sampel perbatasan dari kelas mayoritas (`nv`) salah diprediksi sebagai kelas langka (*false positives* kelas minoritas meningkat tajam). Karena **ACC** dihitung langsung terhadap proporsi test set (yang juga ~67% didominasi `nv`), ACC keseluruhan jatuh drastis meskipun **macro AUC masih terjaga di `0.8961 ± 0.0020`** (`97,73%` dari target paper).
   - **Saran perbaikan**: untuk eksperimen lanjutan pada DermaMNIST, hindari *inverse class frequency* linear penuh bersama Focal Loss bila tujuan optimasi mencakup overall ACC; gunakan bobot yang diperhalus (mis. $\sqrt{N/(C \cdot N_c)}$ atau *Effective Number of Samples*) dan padukan dengan augmentasi data (`flip_rot`/`randaugment`) atau evaluasi menggunakan *balanced accuracy* / F1-macro.

5. **Poin Penjelasan Kode (`src/train.py`) untuk Presentasi**:
   - **Stabilitas numerik `FocalLoss`**: Menggunakan `F.log_softmax(logits, dim=-1)` bukan `torch.log(torch.softmax(...))` agar terhindar dari `log(0)` (`NaN`) dan tetap kompatibel baik dengan shape label `(N, 1)` bawaan MedMNIST maupun `(N,)` setelah `squeeze`.
   - **Kepatuhan Aturan Emas & anti *merge conflict***: Perubahan hanya berada di `FocalLoss`, `compute_class_weights`, `build_criterion`, logging `results.csv`, dan blok argumen Anggota 3 di `get_parser()`, sehingga `python src/train.py` tanpa flag tetap identik 100% dengan baseline dan tidak berbenturan dengan bagian Anggota 1 (`dataset.py`), Anggota 2 (`build_optimizer`/`build_scheduler`), maupun Anggota 4 (`models.py`).
