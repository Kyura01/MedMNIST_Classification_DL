# Laporan Eksperimen Anggota 2 — Training Loop, Optimizer & Learning Rate Scheduler

- **Peran**: Anggota 2 (Loop pelatihan, penjadwal *learning rate*, *early stopping*, dan sumbu eksperimen optimizer & LR scheduler)
- **Branch**: `exp2-optimizer`
- **Modul Utama**: [`src/train.py`](../../src/train.py)
- **Dataset**: DermaMNIST (HAM10000, 7 kelas, input `3 x 28 x 28`, split resmi: `7.007` train / `1.003` val / `2.005` test)
- **Model & Target Paper**: ResNet-18 (28x28) — Paper *MedMNIST v2* Tabel 3: **AUC = 0.917**, **ACC = 0.735** (ambang minimal 95%: AUC >= 0.871, ACC >= 0.698)

---

## 1. Implementasi Bagian Reproduksi (`src/train.py`)

Sesuai pembagian tugas, komponen loop pelatihan, optimizer, penjadwal *learning rate*, dan *early stopping* diimplementasikan pada [`src/train.py`](../../src/train.py) dengan tetap menjaga perilaku *default* 100% identik dengan kode resmi *MedMNIST/experiments*:

1. **Loop Pelatihan (`train_one_epoch`, baris 125–140 & `main`, baris 223–248)**:
   - Menjalankan 100 epoch (`--num_epochs 100`) dengan *batch size* `128`.
   - Setiap iterasi melakukan `optimizer.zero_grad()`, *forward pass*, perhitungan loss (`CrossEntropyLoss` untuk multi-class), `loss.backward()`, dan `optimizer.step()`.
2. **Optimizer & LR Scheduler Default (`build_optimizer`, baris 100–108 & `build_scheduler`, baris 111–119)**:
   - Optimizer default: `torch.optim.Adam(lr=0.001, weight_decay=0.0)`.
   - Scheduler default: `torch.optim.lr_scheduler.MultiStepLR(milestones=[50, 75], gamma=0.1)` (diambil dari `0.5 * num_epochs` dan `0.75 * num_epochs`), dipanggil tiap akhir epoch (`scheduler.step()`, baris 235–236).
3. **Early Stopping Berbasis Validation AUC (baris 218–220, 244–246, 257–262)**:
   - Setiap epoch, model dievaluasi pada `val_loader` (`evaluate`).
   - Jika `va_auc > best_auc`, bobot model (`best_state = deepcopy(model.state_dict())`) dan `best_epoch` disimpan.
   - Setelah 100 epoch selesai, `best_state` dimuat kembali dan dievaluasi **sekali** pada `test_loader` untuk angka laporan.

---

## 2. Sumbu Eksperimen: Optimizer & Learning Rate Scheduler (`--optimizer`, `--scheduler`)

Sesuai **Aturan Emas**, seluruh variasi dijalankan lewat argumen CLI `--optimizer` (`adam` / `adamw` / `sgd`) dan `--scheduler` (`multistep` / `cosine` / `none`). Faktor lain (model ResNet-18, input 28x28, CrossEntropyLoss, tanpa augmentasi `--augment none`, 100 epoch, batch size 128, seed `[0, 1, 2]`) dipertahankan sama.

| Variasi | Flag CLI | Konfigurasi Optimizer & Scheduler | Hipotesis pada DermaMNIST |
|---|---|---|---|
| Baseline | *(default)* | `Adam (lr=0.001)` + `MultiStepLR [50, 75]` | Acuan reproduksi paper (AUC ~0.917, ACC ~0.735). |
| Adam + Cosine | `--optimizer adam --scheduler cosine` | `Adam (lr=0.001)` + `CosineAnnealingLR (T_max=100)` | Penurunan LR bertahap (*smooth decay*) diharapkan menstabilkan konvergensi dibanding penurunan bertahap di epoch 50 dan 75. |
| AdamW + Cosine | `--optimizer adamw --weight_decay 1e-4 --scheduler cosine` | `AdamW (lr=0.001, wd=1e-4)` + `CosineAnnealingLR` | *Decoupled weight decay* pada AdamW diharapkan mengurangi *overfitting* pada DermaMNIST. |
| SGD + Cosine | `--optimizer sgd --lr 0.05 --weight_decay 5e-4 --scheduler cosine` | `SGD (lr=0.05, momentum=0.9, nesterov=True, wd=5e-4)` + `CosineAnnealingLR` | SGD + Nesterov momentum sering memberi generalisasi yang stabil pada ResNet jika *learning rate* disesuaikan (`0.05`). |

---

## 3. Cara Menjalankan Eksperimen (Google Colab GPU T4)

Gunakan notebook [`run_exp2_colab.ipynb`](./run_exp2_colab.ipynb) atau jalankan perintah berikut dari root repositori pada branch `exp2-optimizer`:

```bash
# 1. Baseline (Adam + MultiStepLR)
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --exp exp2_baseline --run exp2_baseline_seed${s}
done

# 2. Adam + CosineAnnealingLR
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --optimizer adam --scheduler cosine --exp exp2_adam_cosine --run exp2_adam_cosine_seed${s}
done

# 3. AdamW + CosineAnnealingLR
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --optimizer adamw --weight_decay 1e-4 --scheduler cosine --exp exp2_adamw_cosine --run exp2_adamw_cosine_seed${s}
done

# 4. SGD + CosineAnnealingLR
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --model_flag resnet18 --download --as_rgb --num_epochs 100 --batch_size 128 --seed $s --optimizer sgd --lr 0.05 --weight_decay 5e-4 --scheduler cosine --exp exp2_sgd_cosine --run exp2_sgd_cosine_seed${s}
done

# 5. Rekap rata-rata ± simpangan baku 3 seed
python src/aggregate.py --results ./output/results.csv --save experiments/exp2_optimizer/hasil_exp2_3seed.csv
```

---

## 4. Hasil Eksperimen (3 Seed: `0, 1, 2`)

Sumber data: [`hasil_exp2_3seed.csv`](./hasil_exp2_3seed.csv) dan rincian per run di [`hasil_exp2_per_seed.csv`](./hasil_exp2_per_seed.csv) (ResNet-18, input `3 x 28 x 28`, 100 epoch, DermaMNIST). Bukti eksekusi lengkap beserta kurva pelatihan dan *learning rate* tersimpan pada [`run_exp2_colab.ipynb`](./run_exp2_colab.ipynb).

### Rekap Rerata ± Simpangan Baku (3 Seed)

| Eksperimen | Optimizer & Scheduler | Test AUC (Mean ± Std) | Test ACC (Mean ± Std) | Capaian AUC vs Paper | Capaian ACC vs Paper | Status |
|---|---|---|---|---|---|---|
| `exp2_baseline` | `Adam + MultiStepLR` | `0.9129 ± 0.0044` | **`0.7483 ± 0.0090`** | `99.56%` (0.9129 / 0.917) | **`101.81%`** (0.7483 / 0.735) | **Tercapai** |
| `exp2_adam_cosine` | `Adam + CosineAnnealingLR` | `0.9142 ± 0.0038` | `0.7435 ± 0.0024` | `99.69%` (+0.0012 vs baseline) | `101.15%` (-0.0048 vs baseline) | **Tercapai** |
| `exp2_adamw_cosine` | `AdamW + CosineAnnealingLR` | **`0.9148 ± 0.0027`** | `0.7430 ± 0.0089` | **`99.76%`** (+0.0019 vs baseline) | `101.09%` (-0.0053 vs baseline) | **Tercapai** |
| `exp2_sgd_cosine` | `SGD + CosineAnnealingLR` | `0.9105 ± 0.0009` | `0.7388 ± 0.0106` | `99.29%` (-0.0024 vs baseline) | `100.52%` (-0.0095 vs baseline) | **Tercapai** |

### Ringkasan Per Seed (`hasil_exp2_per_seed.csv`)

| Run | Seed | Best Epoch | Val AUC | Val ACC | Test AUC | Test ACC |
|---|---|---|---|---|---|---|
| `exp2_baseline_seed0` | 0 | 9 | 0.9220 | 0.7547 | 0.9080 | 0.7397 |
| `exp2_baseline_seed1` | 1 | 8 | 0.9242 | 0.7617 | 0.9145 | 0.7576 |
| `exp2_baseline_seed2` | 2 | 12 | 0.9273 | 0.7627 | 0.9164 | 0.7476 |
| `exp2_adam_cosine_seed0` | 0 | 9 | 0.9236 | 0.7597 | 0.9098 | 0.7426 |
| `exp2_adam_cosine_seed1` | 1 | 9 | 0.9233 | 0.7547 | 0.9162 | 0.7461 |
| `exp2_adam_cosine_seed2` | 2 | 12 | 0.9262 | 0.7677 | 0.9166 | 0.7416 |
| `exp2_adamw_cosine_seed0` | 0 | 9 | 0.9243 | 0.7637 | 0.9129 | 0.7367 |
| `exp2_adamw_cosine_seed1` | 1 | 8 | 0.9281 | 0.7587 | 0.9180 | 0.7531 |
| `exp2_adamw_cosine_seed2` | 2 | 12 | 0.9248 | 0.7507 | 0.9136 | 0.7392 |
| `exp2_sgd_cosine_seed0` | 0 | 29 | 0.9168 | 0.7338 | 0.9107 | 0.7302 |
| `exp2_sgd_cosine_seed1` | 1 | 17 | 0.9162 | 0.7557 | 0.9095 | 0.7357 |
| `exp2_sgd_cosine_seed2` | 2 | 27 | 0.9200 | 0.7607 | 0.9113 | 0.7506 |

---

## 5. Analisis Hasil Eksperimen & Poin Presentasi

1. **Validasi Reproduksi Baseline (`exp2_baseline`)**:
   - Baseline (`Adam lr=0.001 + MultiStepLR`) mencapai **AUC `0.9129 ± 0.0044` (99,56% dari paper `0.917`)** dan **ACC `0.7483 ± 0.0090` (101,81% dari paper `0.735`)**, melampaui ambang minimal 95% dari dosen (`AUC >= 0,871`, `ACC >= 0,698`). Ini membuktikan loop pelatihan, optimizer, LR scheduler, dan mekanisme *early stopping* di `src/train.py` mereplikasi pengaturan paper dengan akurat.
2. **Pengaruh Scheduler (`MultiStepLR` vs `CosineAnnealingLR` pada `Adam`)**:
   - Mengganti `MultiStepLR` dengan `CosineAnnealingLR` meningkatkan **rerata Test AUC** (`0.9129` → `0.9142`) sekaligus menurunkan varians antar seed (`std AUC` turun dari `0.0044` → `0.0038`, dan `std ACC` turun signifikan dari `0.0090` → `0.0024`), walaupun rerata ACC sedikit di bawah baseline (`0.7435` vs `0.7483`).
   - Pada ketiga seed, `Adam` (baik `MultiStepLR` maupun `CosineAnnealingLR`) mencapai `best_epoch` sangat cepat di **epoch 8–12** sebelum mulai *overfit* (karena eksperimen ini mengisolasi faktor optimizer/scheduler tanpa augmentasi). Karena puncak validasi tercapai sebelum milestone pertama `MultiStepLR` (epoch 50), *cosine decay* mulai menurunkan LR secara halus sejak awal dan menghasilkan kualitas probabilitas (AUC) yang sedikit lebih konsisten.
3. **Perbandingan Optimizer (`Adam` vs `AdamW` vs `SGD + Nesterov`)**:
   - **`AdamW + CosineAnnealingLR` mencatat rerata Test AUC tertinggi (`0.9148 ± 0.0027`, 99,76% paper)** dengan varians AUC lebih rendah dibanding `Adam` (`std = 0.0027` vs `0.0044`), serta menghasilkan AUC terbaik pada `seed 1` (`0.9180`). *Decoupled weight decay* (`1e-4`) membantu regularisasi bobot secara merata di luar gradien adaptif Adam.
   - **`SGD (lr=0.05, momentum=0.9, nesterov) + CosineAnnealingLR`** tetap memenuhi target paper (`AUC 0.9105 ± 0.0009` = `99,29%` paper; `ACC 0.7388 ± 0.0106` = `100,52%` paper) dengan **konsistensi AUC paling ketat (`std AUC = 0.0009`)**. Berbeda dari keluarga `Adam` yang memuncak di epoch `8–12`, `SGD` konvergen lebih bertahap dan mencapai **`best_epoch` di epoch 17–29**.
4. **Poin Penjelasan Kode (`src/train.py`) untuk Video / Tanya Jawab**:
   - **Mengapa `scheduler.step()` dipanggil di akhir setiap epoch (baris 235–236)?** Karena `MultiStepLR` dan `CosineAnnealingLR` menjadwalkan LR per epoch, sedangkan pencatatan `row["lr"]` di baris 226 dilakukan sebelum `scheduler.step()` agar mencatat LR aktif pada epoch berjalan.
   - **Mengapa memilih model terbaik dari `val_auc`, bukan epoch terakhir?** Pada dataset medis seperti DermaMNIST, model mulai *overfit* setelah epoch ~8–29; menyimpan `best_state` saat `va_auc > best_auc` menjaga model dengan generalisasi terbaik.
   - **Mengapa `test_loader` hanya dievaluasi sekali setelah training selesai (baris 257–262)?** Agar tidak terjadi *data leakage* saat pemilihan model (*early stopping*).
