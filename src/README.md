# PAPER_TO_CODE: MedMNIST v2

Peta dari isi paper ke kode di repositori ini. Setiap baris menunjukkan bagian paper, apa yang dikatakan paper, dan lokasi implementasinya di kode.

**Paper:** Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* arXiv:2110.14795v2 (2022). Scientific Data, 10, 41 (2023).

**Dataset kelompok:** DermaMNIST (HAM10000, citra dermatoskop lesi kulit, multi-class 7 kelas, 10.015 citra, split 7.007 / 1.003 / 2.005, sumber 3×600×450 diubah ke 3×28×28).

**Kode rujukan resmi:**
* [MedMNIST/MedMNIST](https://github.com/MedMNIST/MedMNIST): library dataset dan evaluator (`pip install medmnist`)
* [MedMNIST/experiments](https://github.com/MedMNIST/experiments): skrip pelatihan baseline (`MedMNIST2D/train_and_eval_pytorch.py`, `MedMNIST2D/models.py`)

**File di repositori ini** (semua di folder `src/`):

| File | Isi | Asal |
|---|---|---|
| `dataset.py` | split resmi, transformasi, augmentasi, dan `DataLoader` | replikasi bagian data `MedMNIST2D/train_and_eval_pytorch.py`, ditambah augmentasi |
| `models.py` | ResNet-18 / ResNet-50 untuk citra 28x28, ditambah SE, CBAM, dropout, dan pemuat bobot ImageNet | replikasi `MedMNIST2D/models.py` |
| `train.py` | pembangun model, loss, optimizer, scheduler, pelatihan, pemilihan model, evaluasi, pencatatan hasil | replikasi `MedMNIST2D/train_and_eval_pytorch.py` |
| `aggregate.py` | rerata dan simpangan baku antar seed, capaian terhadap Tabel 3 | tambahan kelompok |
| `MedMNIST_Tubes_Colab.ipynb` | notebook Google Colab untuk reproduksi baseline | tambahan kelompok |

---

## 1. Data dan pra pemrosesan

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Methods, Design Principles | Semua citra sudah diubah ke format 28x28 dengan interpolasi cubic spline | Dilakukan oleh penulis paper saat membuat file `.npz`. Kode hanya memuat file tersebut lewat library `medmnist` | `dataset.py` baris 86 sampai 89 (`data_class(split=...)`) |
| Methods, Design Principles | Split resmi train / validation / test disediakan untuk setiap subset | Split resmi dipakai langsung, tidak membuat split sendiri | `dataset.py` baris 86 sampai 89 (`split="train"`, `"val"`, `"test"`) |
| Methods, Table 2 | Jenis tugas: multi-class (MC), binary-class (BC), multi-label (ML), ordinal regression (OR) | Jenis tugas dibaca dari `INFO[data_flag]["task"]`. OR diperlakukan sebagai multi-class, sama dengan kode resmi | `dataset.py` baris 73 sampai 76, konstanta `MULTI_LABEL` di `train.py` baris 46 |
| Technical Validation, Baseline Methods | *"The input channel is always 3 since we convert gray-scale images into RGB images"* | Flag `--as_rgb` membuat library menyalin kanal abu abu menjadi 3 kanal | `dataset.py` baris 75 dan 81, argumen di `train.py` baris 393 |
| Technical Validation, Baseline Methods | Resolusi input 28 atau 224 (diperbesar dari 28) | Flag `--resize` menambah `Resize((224, 224), NEAREST)`. Interpolasi NEAREST mengikuti kode resmi | `dataset.py` baris 37 sampai 38 (di dalam `build_transforms`, baris 30 sampai 65), argumen di `train.py` baris 392 |
| Kode resmi (tidak ditulis di paper) | Normalisasi piksel | `ToTensor()` lalu `Normalize(mean=0.5, std=0.5)` sehingga nilai berada di rentang [-1, 1] | `dataset.py` baris 40 sampai 43 |
| Kode resmi (tidak ditulis di paper) | Urutan data latih diacak setiap epoch | `DataLoader(..., shuffle=True)` dengan `torch.Generator` yang diberi seed | `dataset.py` baris 91 dan 98 |

## 2. Model

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Technical Validation, Baseline Methods | ResNet dengan 4 residual layer, setiap layer berisi beberapa blok konvolusi, batch normalization, dan ReLU | Kelas `ResNet` dengan `layer1` sampai `layer4` | `models.py` baris 139 sampai 176 |
| Baseline Methods | ResNet-18 | `BasicBlock` dengan susunan blok [2, 2, 2, 2] | `models.py` baris 80 (`BasicBlock`), baris 179 (`ResNet18`) |
| Baseline Methods | ResNet-50 | `Bottleneck` dengan susunan blok [3, 4, 6, 3] | `models.py` baris 108 (`Bottleneck`), baris 183 (`ResNet50`) |
| Kode resmi (tidak ditulis di paper) | Penyesuaian ResNet untuk citra kecil 28x28 | `conv1` 3x3 stride 1 tanpa maxpool (berbeda dari ResNet ImageNet yang memakai 7x7 stride 2 dan maxpool) | `models.py` baris 149 |
| Kode resmi | Sambungan residual | `out += self.shortcut(x)`, shortcut konvolusi 1x1 bila dimensi berubah | `models.py` baris 92 sampai 97 dan 104 (`BasicBlock`), baris 135 (`Bottleneck`) |
| Kode resmi | Kepala klasifikasi | Global average pooling lalu satu layer linear | `models.py` baris 155, 157, dan 173 sampai 176 |
| Kode resmi | Model untuk input 224 | Memakai ResNet torchvision standar tanpa bobot pretrained, layer `fc` diganti sesuai jumlah kelas | `train.py` baris 63 sampai 73 (`build_model`, cabang `args.resize`) |

## 3. Fungsi loss

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Baseline Methods | *"we use cross entropy-loss"* | `nn.CrossEntropyLoss()` untuk multi-class, binary-class, dan ordinal regression | `train.py` baris 145 sampai 146 (`build_criterion`, baris 133 sampai 153) |
| Kode resmi | Tugas multi-label (ChestMNIST) | `nn.BCEWithLogitsLoss()` (binary cross entropy per label) | `train.py` baris 134 sampai 137 |

Persamaan yang diimplementasikan:

Cross entropy untuk $N$ sampel dan $C$ kelas, dengan $z$ adalah logit keluaran model:

$$\mathcal{L}_{CE} = -\frac{1}{N}\sum_{n=1}^{N}\log\frac{e^{z_{n,y_n}}}{\sum_{c=1}^{C}e^{z_{n,c}}}$$

Binary cross entropy untuk multi-label dengan $L$ label dan $\sigma$ fungsi sigmoid:

$$\mathcal{L}_{BCE} = -\frac{1}{NL}\sum_{n=1}^{N}\sum_{l=1}^{L}\left[y_{n,l}\log\sigma(z_{n,l}) + (1-y_{n,l})\log(1-\sigma(z_{n,l}))\right]$$

## 4. Pelatihan

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Baseline Methods | Batch size 128 | `--batch_size` default 128 | `train.py` baris 390 |
| Baseline Methods | Optimizer Adam | `torch.optim.Adam` | `train.py` baris 157 sampai 158 (`build_optimizer`, baris 156 sampai 164) |
| Baseline Methods | Learning rate awal 0.001 | `--lr` default 0.001 | `train.py` baris 397 |
| Baseline Methods | Dilatih 100 epoch | `--num_epochs` default 100, perulangan epoch | `train.py` baris 387, baris 311 |
| Baseline Methods | *"delaying the learning rate by 0.1 after 50 and 75 epochs"* | `MultiStepLR(milestones=[50, 75], gamma=0.1)` dengan milestone = 0.5 dan 0.75 dari jumlah epoch | `train.py` baris 168 sampai 170 (`build_scheduler`), dipanggil baris 323 sampai 324 |
| Kode resmi | Satu langkah pelatihan | forward, hitung loss, `loss.backward()`, `optimizer.step()` | `train.py` baris 181 sampai 196 (`train_one_epoch`), baris 193 sampai 194 |

Jadwal learning rate yang dihasilkan untuk 100 epoch:

$$\eta(e) = \begin{cases}10^{-3} & 0 \le e < 50\\ 10^{-4} & 50 \le e < 75\\ 10^{-5} & 75 \le e < 100\end{cases}$$

## 5. Validasi dan pemilihan model

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Baseline Methods | *"with a simple early-stopping strategy on validation set"* | Setiap epoch model dievaluasi di validation set. Bobot dengan AUC validation tertinggi disimpan sebagai model terbaik. Pelatihan tetap berjalan sampai 100 epoch, sama dengan kode resmi | `train.py` baris 313, 332 sampai 334 |
| Kode resmi | Model terbaik disimpan | `best_model.pth` berisi `{"net": state_dict}` | `train.py` baris 338 |

## 6. Pengujian dan metrik

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Technical Validation, Evaluation | Area Under ROC Curve (AUC) dan Accuracy (ACC) sebagai metrik | `medmnist.Evaluator(data_flag, split).evaluate(y_score)` mengembalikan AUC dan ACC | `train.py` baris 199 sampai 217 (`evaluate`), baris 216 |
| Kode resmi | Skor prediksi | Softmax untuk multi-class / binary-class, sigmoid untuk multi-label | `train.py` baris 208 dan 212 |
| Kode resmi | Angka yang dilaporkan | Model terbaik (dari validation) dievaluasi sekali pada train, val, dan test | `train.py` baris 345 sampai 350 |
| Library `medmnist/evaluator.py` | Cara menghitung AUC dan ACC per jenis tugas | Lihat persamaan di bawah | fungsi `getAUC` dan `getACC` di library `medmnist` |

Cara `medmnist.Evaluator` menghitung metrik:

* **Multi-class / ordinal regression:** AUC adalah rerata AUC one-vs-rest dari setiap kelas. ACC memakai $\hat{y} = \arg\max_c p_c$.

$$\text{AUC} = \frac{1}{C}\sum_{c=1}^{C}\text{AUC}\left(\mathbb{1}[y=c],\ p_c\right), \qquad \text{ACC} = \frac{1}{N}\sum_{n=1}^{N}\mathbb{1}\left[\arg\max_c p_{n,c} = y_n\right]$$

* **Binary-class:** AUC dari skor kelas positif. ACC dengan ambang 0.5.
* **Multi-label:** AUC dan ACC dihitung per label (ACC dengan ambang 0.5) lalu dirata ratakan antar label.

## 7. Protokol agar hasil sebanding dengan paper

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Background & Summary, Benchmark on Each Dataset | *"All benchmark experiments are repeated at least 3 times"*, angka yang dilaporkan adalah rerata minimal 3 percobaan | Argumen `--seed`, setiap eksperimen dijalankan dengan seed 0, 1, 2 | `train.py` baris 52 sampai 59 (`set_seed`), 252, 399. `dataset.py` baris 91 |
| Tabel 3 | Angka target AUC dan ACC test setiap subset 2D | Disalin ke kamus `PAPER` untuk menghitung capaian | `aggregate.py` baris 13 sampai 34 |
| Ketentuan tugas (bukan dari paper) | Capaian = hasil dibagi angka paper. Tercapai bila minimal 95% | Fungsi `status` dan kolom `capaian_auc`, `capaian_acc` | `aggregate.py` baris 37 sampai 42, 53 sampai 59 |
| Kode resmi | Semua hasil tercatat | Setiap run menambah satu baris ke `output/results.csv`, riwayat per epoch ke `history.csv` | `train.py` baris 339 sampai 342, 364 sampai 378 |

## 8. Perbedaan dengan kode resmi

| Kode resmi | Repositori ini | Pengaruh ke hasil |
|---|---|---|
| Metrik train, val, dan test dihitung setiap epoch (hanya untuk log) | Hanya val yang dihitung setiap epoch. Flag `--log_all` mengembalikan perilaku kode resmi (`train.py` baris 319 sampai 321) | Tidak ada. Pemilihan model tetap dari AUC validation |
| `tensorboardX.SummaryWriter` | `torch.utils.tensorboard.SummaryWriter` | Tidak ada, hanya logging |
| `resnet18(pretrained=False)` | `resnet18(weights=None)` | Tidak ada, nama argumen versi torchvision baru |
| `PIL.Image.NEAREST` | `InterpolationMode.NEAREST` | Tidak ada, nama konstanta versi baru |
| Seed tidak diatur | `--seed` mengatur seed Python, NumPy, PyTorch, dan urutan DataLoader | Hasil bisa diulang dan antar eksperimen sebanding |
| Satu transform untuk semua split | Transform train dan evaluasi dipisah agar augmentasi hanya untuk data latih (`dataset.py` baris 63 sampai 64) | Tidak ada selama `--augment none` (default) |

## 9. Eksperimen tambahan (di luar paper)

Semua flag default mati, sehingga tanpa flag tambahan `train.py` menjalankan baseline paper.

| Nama | Eksperimen | Flag | Lokasi |
|---|---|---|---|
| Fanisa Aulia Safitri | Augmentasi data | `--augment none / flip_rot / trivial / randaugment` | `dataset.py` baris 45 sampai 64 (`build_transforms`), argumen di `train.py` baris 408 sampai 410. Hasil: `experiments/exp1_augmentasi/` |
| Aprililianti | Optimizer dan penjadwal learning rate | `--optimizer adam / adamw / sgd`, `--scheduler multistep / cosine / none` | `train.py` baris 156 sampai 175 (`build_optimizer`, `build_scheduler`), argumen baris 411 sampai 412. Hasil: `experiments/exp2_optimizer/` |
| Anisah Octa Rohila | Loss dan regularisasi | `--loss ce / label_smoothing / focal`, `--label_smoothing`, `--focal_gamma`, `--focal_alpha none / balanced`, `--weight_decay`, `--class_weighted` | `train.py` baris 86 sampai 122 (`FocalLoss`), 125 sampai 130 (`compute_class_weights`), 133 sampai 153 (`build_criterion`), argumen baris 413 sampai 422. Hasil: `experiments/exp3_loss_reg/` |
| Ahmad Ali Mukti | Arsitektur | `--pretrained` (bobot ImageNet ke layer1 sampai layer4), `--dropout`, `--se` (blok Squeeze and Excitation), `--cbam` (channel + spatial attention, posisi sama dengan SE, tidak bisa bersama `--se`) | `models.py` baris 20 sampai 32 (`SEBlock`), 35 sampai 77 (`ChannelAttention`, `SpatialAttention`, `CBAMBlock`), 102 sampai 103 dan 133 sampai 134 (attention sebelum penjumlahan shortcut), 156 dan 175 (`dropout`), 187 sampai 211 (`load_imagenet_weights`). `train.py` baris 62 sampai 83 (`build_model`), argumen baris 423 sampai 427. Hasil: `experiments/exp4_arsitektur/` |

## 10. Cara menjalankan

Jalankan dari root repositori.

```bash
pip install medmnist

# Baseline paper: ResNet-18, input 28, 3 seed
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --exp baseline
done

# Rekap hasil dan capaian terhadap Tabel 3
python src/aggregate.py --results ./output/results.csv
```

## 11. Hasil reproduksi

Angka paper diambil dari Tabel 3 (DermaMNIST). Ambang 95% untuk ResNet-18 (28) adalah AUC ≥ 0,871 dan ACC ≥ 0,698. Nilai kami adalah rerata ± simpangan baku test set dari seed 0, 1, 2 (run `exp1_baseline`).

| Subset | Model | AUC paper | AUC kami (rerata ± std) | ACC paper | ACC kami (rerata ± std) | Capaian AUC | Capaian ACC | Status |
|---|---|---|---|---|---|---|---|---|
| DermaMNIST | ResNet-18 (28) | 0,917 | 0,9151 ± 0,0023 | 0,735 | 0,7433 ± 0,0055 | 99,79% | 101,13% | Tercapai |

Baseline yang dijalankan ulang secara terpisah oleh Aprililianti (`exp2_baseline`: AUC 0,9129, ACC 0,7483) dan Anisah Octa Rohila (`exp3_baseline`: AUC 0,9150, ACC 0,7453) juga mencapai target. Kelompok hanya mereproduksi ResNet-18 dengan input 28, sesuai target tugas.
