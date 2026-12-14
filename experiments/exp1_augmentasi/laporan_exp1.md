# Laporan Eksperimen Anggota 1 — Pra-pemrosesan, DataLoader & Augmentasi Data

- **Nama**: Fanisa Aulia Safitri
- **Peran**: Anggota 1 (Pra-pemrosesan data, transformasi, `DataLoader`, dan sumbu eksperimen augmentasi data)
- **Branch**: `exp1-augmentasi`
- **Modul Utama**: [`src/dataset.py`](../../src/dataset.py) (terintegrasi dengan [`src/train.py`](../../src/train.py))
- **Dataset**: DermaMNIST (HAM10000, 7 kelas, input `3 x 28 x 28`, split resmi: `7.007` train / `1.003` val / `2.005` test)
- **Model & Target Paper**: ResNet-18 (28x28) — Paper *MedMNIST v2* Tabel 3: **AUC = 0.917**, **ACC = 0.735** (ambang minimal 95%: AUC >= 0.871, ACC >= 0.698)

---

## 1. Implementasi Bagian Reproduksi (`src/dataset.py`)

Sesuai pembagian tugas, komponen pra-pemrosesan data dan `DataLoader` dipisahkan dari `src/train.py` ke modul [`src/dataset.py`](../../src/dataset.py) dengan tetap mempertahankan perilaku default baseline 100% identik dengan kode resmi *MedMNIST/experiments*:

1. **Split Resmi MedMNIST (`build_dataloaders`)**:
   - Memuat `DermaMNIST(split="train" / "val" / "test")` secara langsung melalui library `medmnist` tanpa membuat pembagian data baru.
   - Menggunakan `--as_rgb` agar citra selalu berbentuk 3 kanal (`C = 3`), sesuai pernyataan paper (*"The input channel is always 3"*).
2. **Transformasi Evaluasi & Baseline (`build_transforms`)**:
   - Jika `--resize` aktif: `transforms.Resize((224, 224), interpolation=InterpolationMode.NEAREST)`.
   - Konversi dan normalisasi resmi: `transforms.ToTensor()` dilanjutkan `transforms.Normalize(mean=[0.5], std=[0.5])` sehingga rentang piksel menjadi `[-1, 1]`.
   - `eval_tf` untuk `train_ds_eval`, `val_ds`, dan `test_ds` **tidak pernah** menggunakan augmentasi agar evaluasi antar variasi adil dan konsisten.
3. **Reproduksibilitas DataLoader**:
   - `train_loader` memakai `shuffle=True` dengan `generator=torch.Generator().manual_seed(args.seed)`.
   - `val_loader` dan `test_loader` memakai `shuffle=False`, `batch_size=128`, dan `pin_memory=(device.type == "cuda")`.

---

## 2. Sumbu Eksperimen: Augmentasi Data (`--augment` / `--aug`)

Sesuai **Aturan Emas**, seluruh variasi ditambahkan lewat argumen CLI `--augment` (atau alias `--aug`) dengan default `"none"`. Faktor lain (model ResNet-18, CrossEntropyLoss, Adam `lr=0.001`, MultiStepLR `[50, 75]`, 100 epoch, batch size 128, seed `[0, 1, 2]`) dipertahankan sama persis.

| Variasi | Flag CLI | Transformasi Tambahan (hanya `train`) | Hipotesis pada DermaMNIST |
|---|---|---|---|
| Baseline (Tanpa Augmentasi) | `--augment none` (default) | Tidak ada | Menjadi acuan reproduksi paper (AUC ~0.917, ACC ~0.735). |
| Flip & Rotasi Kecil | `--augment flip_rot` | `RandomHorizontalFlip()`, `RandomRotation(15)` | Lesi kulit bersifat invarian terhadap cermin horizontal dan rotasi ringan; diharapkan mengurangi overfitting pada kelas minoritas tanpa merusak warna/tekstur dermatoskopi. |
| TrivialAugment | `--augment trivial` | `TrivialAugmentWide()` | Menerapkan 1 augmentasi acak per citra; lebih ringan dari RandAugment, tetapi transformasi warna/geometri kuat pada resolusi 28x28 dapat mengaburkan batas/pigmen lesi. |
| RandAugment | `--augment randaugment` | `RandAugment()` (`num_ops=2, magnitude=9`) | Menggabungkan 2 operasi augmentasi acak; berpotensi meningkatkan generalisasi, namun distorsi warna/shear agresif pada citra medis 28x28 perlu diuji dampaknya terhadap AUC & ACC. |

---

## 3. Cara Menjalankan Eksperimen (Google Colab GPU T4)

Gunakan notebook [`run_exp1_colab.ipynb`](./run_exp1_colab.ipynb) atau jalankan perintah berikut dari root repositori pada branch `exp1-augmentasi`:

```bash
# 1. Baseline (tanpa augmentasi)
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --exp exp1_baseline --run exp1_baseline_seed${s}
done

# 2. Flip & Rotasi Kecil
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --augment flip_rot --exp exp1_flip_rot --run exp1_flip_rot_seed${s}
done

# 3. TrivialAugment
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --augment trivial --exp exp1_trivial --run exp1_trivial_seed${s}
done

# 4. RandAugment
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --augment randaugment --exp exp1_randaugment --run exp1_randaugment_seed${s}
done

# 5. Rekap rata-rata ± simpangan baku 3 seed
python src/aggregate.py --results ./output/results.csv --save experiments/exp1_augmentasi/hasil_exp1_3seed.csv
```

---

## 4. Hasil Eksperimen (3 Seed: `0, 1, 2`)

Sumber data: [`hasil_exp1_3seed.csv`](./hasil_exp1_3seed.csv) dan rincian per run di [`hasil_exp1_per_seed.csv`](./hasil_exp1_per_seed.csv) (ResNet-18, input `3 x 28 x 28`, 100 epoch, DermaMNIST). Bukti eksekusi lengkap beserta kurva pelatihan tersimpan pada [`run_exp1_colab.ipynb`](./run_exp1_colab.ipynb).

### Rekap Rerata ± Simpangan Baku (3 Seed)

| Eksperimen | Augmentasi | Test AUC (Mean ± Std) | Test ACC (Mean ± Std) | Capaian AUC vs Paper | Capaian ACC vs Paper | Status |
|---|---|---|---|---|---|---|
| `exp1_baseline` | `none` (default) | `0.9151 ± 0.0023` | `0.7433 ± 0.0055` | `99.79%` (0.9151 / 0.917) | `101.13%` (0.7433 / 0.735) | **Tercapai** |
| `exp1_flip_rot` | `flip_rot` | `0.9267 ± 0.0008` | `0.7563 ± 0.0019` | `101.05%` (+0.0116 vs baseline) | `102.89%` (+0.0130 vs baseline) | **Tercapai** |
| `exp1_trivial` | `trivial` | `0.9262 ± 0.0018` | `0.7551 ± 0.0038` | `101.00%` (+0.0112 vs baseline) | `102.74%` (+0.0118 vs baseline) | **Tercapai** |
| `exp1_randaugment` | `randaugment` | **`0.9298 ± 0.0045`** | **`0.7574 ± 0.0132`** | **`101.39%`** (+0.0147 vs baseline) | **`103.05%`** (+0.0141 vs baseline) | **Tercapai** |

### Ringkasan Per Seed (`hasil_exp1_per_seed.csv`)

| Run | Seed | Best Epoch | Val AUC | Val ACC | Test AUC | Test ACC |
|---|---|---|---|---|---|---|
| `exp1_baseline_seed0` | 0 | 9 | 0.9245 | 0.7537 | 0.9124 | 0.7397 |
| `exp1_baseline_seed1` | 1 | 9 | 0.9238 | 0.7607 | 0.9165 | 0.7496 |
| `exp1_baseline_seed2` | 2 | 12 | 0.9257 | 0.7787 | 0.9163 | 0.7406 |
| `exp1_flip_rot_seed0` | 0 | 28 | 0.9314 | 0.7517 | 0.9259 | 0.7541 |
| `exp1_flip_rot_seed1` | 1 | 24 | 0.9312 | 0.7557 | 0.9265 | 0.7571 |
| `exp1_flip_rot_seed2` | 2 | 29 | 0.9306 | 0.7527 | 0.9276 | 0.7576 |
| `exp1_trivial_seed0` | 0 | 29 | 0.9299 | 0.7697 | 0.9255 | 0.7516 |
| `exp1_trivial_seed1` | 1 | 35 | 0.9294 | 0.7727 | 0.9282 | 0.7591 |
| `exp1_trivial_seed2` | 2 | 39 | 0.9317 | 0.7777 | 0.9249 | 0.7546 |
| `exp1_randaugment_seed0` | 0 | 50 | 0.9300 | 0.7637 | 0.9348 | 0.7681 |
| `exp1_randaugment_seed1` | 1 | 28 | 0.9305 | 0.7448 | 0.9261 | 0.7426 |
| `exp1_randaugment_seed2` | 2 | 39 | 0.9277 | 0.7627 | 0.9284 | 0.7616 |

---

## 5. Analisis Hasil Eksperimen & Poin Presentasi

1. **Validasi Reproduksi Baseline (`exp1_baseline`)**:
   - Baseline tanpa augmentasi (`--augment none`) mencapai **AUC `0.9151 ± 0.0023` (99,79% dari paper `0.917`)** dan **ACC `0.7433 ± 0.0055` (101,13% dari paper `0.735`)**, melampaui ambang minimal 95% dari dosen (`AUC >= 0,871`, `ACC >= 0,698`). Hal ini memastikan implementasi pra-pemrosesan, transformasi, dan `DataLoader` di `src/dataset.py` telah mereproduksi pengaturan paper secara akurat.
2. **Dampak Seluruh Variasi Augmentasi (Penundaan Overfitting)**:
   - Ketiga metode augmentasi (`flip_rot`, `trivial`, dan `randaugment`) **konsisten meningkatkan kedua metrik (AUC dan ACC)** dibandingkan baseline pada DermaMNIST.
   - Dari kolom `best_epoch`, baseline mencapai AUC validasi puncak sangat cepat pada **epoch 9–12** lalu mulai *overfit*, sedangkan augmentasi menunda titik *overfit* hingga **epoch 24–29 (`flip_rot`)**, **29–39 (`trivial`)**, dan **28–50 (`randaugment`)**, sehingga model belajar fitur yang lebih generalis terhadap 7 kelas lesi kulit.
3. **Perbandingan Antar Variasi Augmentasi**:
   - **`RandAugment` (`exp1_randaugment`) mencatat rerata tertinggi** baik pada AUC (`0.9298`, naik `+0.0147`) maupun ACC (`0.7574`, naik `+0.0141`). Namun, simpangan bakunya paling besar (`std ACC = 0.0132`, `std AUC = 0.0045`), terlihat dari rentang antar seed (`seed 0` mencapai `test_acc 0.7681` pada `best_epoch 50`, sementara `seed 1` berhenti di `0.7426` pada `best_epoch 28`) karena 2 operasi acak (`num_ops=2, magnitude=9`) pada citra `28x28` menghasilkan variasi distorsi yang lebih agresif.
   - **`Flip & Rotasi Kecil` (`exp1_flip_rot`) paling stabil dan konsisten** dengan simpangan baku terkecil (`std AUC = 0.0008`, `std ACC = 0.0019`) serta performa sangat dekat dengan `RandAugment` (`AUC 0.9267`, `ACC 0.7563`). Hal ini sesuai dengan karakter citra lesi kulit yang invarian terhadap pencerminan horizontal dan rotasi ringan (±15°) tanpa mengubah informasi warna/pigmen diagnostik.
   - **`TrivialAugmentWide` (`exp1_trivial`)** berada di tengah dengan peningkatan solid (`AUC 0.9262`, `ACC 0.7551`) dan varians jauh lebih kecil dari `RandAugment` (`std ACC = 0.0038` vs `0.0132`), karena hanya menerapkan 1 transformasi acak per citra sehingga lebih aman menjaga struktur lesi `28x28`.
4. **Poin Penjelasan Kode (`src/dataset.py`) untuk Presentasi / Video**:
   - **Mengapa augmentasi hanya dipasang pada `train_tf`, tidak pada `val`/`test`?** Evaluasi pada validation dan test harus mencerminkan distribusi data asli secara deterministik agar pemilihan checkpoint terbaik (`val_auc`) dan perbandingan antar variasi adil.
   - **Mengapa augmentasi diletakkan sebelum `ToTensor()` dan `Normalize()`?** `RandomHorizontalFlip`, `RandomRotation`, `TrivialAugmentWide`, dan `RandAugment` beroperasi pada ruang citra PIL Image (`[0, 255]`) sebelum diubah menjadi tensor ternormalisasi `[-1, 1]`.
   - **Mengapa `DataLoader` memakai `torch.Generator().manual_seed(args.seed)`?** Agar urutan pengacakan batch (`shuffle=True`) identik untuk seed yang sama, sehingga perbedaan metrik murni berasal dari variasi augmentasi yang diuji.
