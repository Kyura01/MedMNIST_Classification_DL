# Laporan Eksperimen Anggota 1 — Pra-pemrosesan, DataLoader & Augmentasi Data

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

> **Status**: Kode modul dan notebook siap dijalankan di Google Colab (GPU T4). Isi tabel di bawah dari `experiments/exp1_augmentasi/hasil_exp1_3seed.csv` setelah eksekusi selesai.

| Eksperimen | Augmentasi | Test AUC (Mean ± Std) | Test ACC (Mean ± Std) | Capaian AUC vs Paper | Capaian ACC vs Paper | Status |
|---|---|---|---|---|---|---|
| `exp1_baseline` | `none` (default) | *(diisi setelah run Colab)* | *(diisi setelah run Colab)* | - | - | - |
| `exp1_flip_rot` | `flip_rot` | *(diisi setelah run Colab)* | *(diisi setelah run Colab)* | - | - | - |
| `exp1_trivial` | `trivial` | *(diisi setelah run Colab)* | *(diisi setelah run Colab)* | - | - | - |
| `exp1_randaugment` | `randaugment` | *(diisi setelah run Colab)* | *(diisi setelah run Colab)* | - | - | - |

---

## 5. Catatan Analisis & Poin Penjelasan Presentasi / Video

1. **Mengapa augmentasi hanya dipasang pada `train_tf`, tidak pada `val`/`test`?**
   Evaluasi pada validation dan test harus mencerminkan distribusi data asli secara deterministik agar pemilihan checkpoint terbaik (`val_auc`) dan perbandingan antar variasi valid.
2. **Mengapa augmentasi diletakkan sebelum `ToTensor()` dan `Normalize()`?**
   `RandomHorizontalFlip`, `RandomRotation`, `TrivialAugmentWide`, dan `RandAugment` beroperasi pada ruang citra piksel (PIL Image RGB `[0, 255]`) sebelum diubah menjadi tensor ternormalisasi `[-1, 1]`.
3. **Mengapa DataLoader memakai `torch.Generator().manual_seed(args.seed)`?**
   Agar urutan pengacakan batch (`shuffle=True`) identik di awal setiap percobaan untuk seed yang sama, sehingga selisih performa antar variasi murni berasal dari metode augmentasi yang diuji.
4. **Analisis setelah hasil Colab tersedia**:
   *(Bandingkan apakah `flip_rot` mengungguli `none` karena invarian spasial lesi kulit, serta apakah `trivial`/`randaugment` menurunkan atau menaikkan AUC/ACC pada resolusi rendah `28x28` — termasuk analisis penyebab jika ada variasi di bawah target 95%).*
