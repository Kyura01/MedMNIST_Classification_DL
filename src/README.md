# PAPER_TO_CODE: MedMNIST v2

Peta dari isi paper ke kode di repositori ini. Setiap baris menunjukkan bagian paper, apa yang dikatakan paper, dan lokasi implementasinya di kode.

**Paper:** Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* arXiv:2110.14795v2 (2022). Scientific Data, 10, 41 (2023).

**Dataset kelompok:** DermaMNIST (HAM10000, citra dermatoskop lesi kulit, multi-class 7 kelas, 10.015 citra, split 7.007 / 1.003 / 2.005, sumber 3×600×450 diubah ke 3×28×28).

**Kode rujukan resmi:**
* [MedMNIST/MedMNIST](https://github.com/MedMNIST/MedMNIST): library dataset dan evaluator (`pip install medmnist`)
* [MedMNIST/experiments](https://github.com/MedMNIST/experiments): skrip pelatihan baseline (`MedMNIST2D/train_and_eval_pytorch.py`, `MedMNIST2D/models.py`)

**File di repositori ini:**

| File | Isi | Asal |
|---|---|---|
| `models.py` | ResNet-18 / ResNet-50 untuk citra 28x28 | replikasi `MedMNIST2D/models.py` |
| `train.py` | pemuatan data, pelatihan, pemilihan model, evaluasi | replikasi `MedMNIST2D/train_and_eval_pytorch.py` |
| `aggregate.py` | rerata dan simpangan baku antar seed, capaian terhadap Tabel 3 | tambahan kelompok |
| `MedMNIST_Tubes_Colab.ipynb` | notebook Google Colab yang menjalankan semua file di atas | tambahan kelompok |

> Nomor baris mengacu pada versi file saat dokumen ini dibuat. Perbarui bila kode berubah.

---

## 1. Data dan pra pemrosesan

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Methods, Design Principles | Semua citra sudah diubah ke format 28x28 dengan interpolasi cubic spline | Dilakukan oleh penulis paper saat membuat file `.npz`. Kode hanya memuat file tersebut lewat library `medmnist` | `train.py` baris 214 sampai 217 (`DataClass(split=...)`) |
| Methods, Design Principles | Split resmi train / validation / test disediakan untuk setiap subset | Split resmi dipakai langsung, tidak membuat split sendiri | `train.py` baris 214 sampai 217 (`split="train"`, `"val"`, `"test"`) |
| Methods, Table 2 | Jenis tugas: multi-class (MC), binary-class (BC), multi-label (ML), ordinal regression (OR) | Jenis tugas dibaca dari `INFO[data_flag]["task"]`. OR diperlakukan sebagai multi-class, sama dengan kode resmi | `train.py` baris 193 sampai 196, konstanta `MULTI_LABEL` baris 48 |
| Technical Validation, Baseline Methods | *"The input channel is always 3 since we convert gray-scale images into RGB images"* | Flag `--as_rgb` membuat library menyalin kanal abu abu menjadi 3 kanal | `train.py` baris 195 dan 209, argumen baris 342 |
| Technical Validation, Baseline Methods | Resolusi input 28 atau 224 (diperbesar dari 28) | Flag `--resize` menambah `Resize((224, 224), NEAREST)`. Interpolasi NEAREST mengikuti kode resmi | `train.py` baris 64 sampai 81 (`build_transforms`), baris 68 |
| Kode resmi (tidak ditulis di paper) | Normalisasi piksel | `ToTensor()` lalu `Normalize(mean=0.5, std=0.5)` sehingga nilai berada di rentang [-1, 1] | `train.py` baris 69 |
| Kode resmi (tidak ditulis di paper) | Urutan data latih diacak setiap epoch | `DataLoader(..., shuffle=True)` | `train.py` baris 221 |

## 2. Model

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Technical Validation, Baseline Methods | ResNet dengan 4 residual layer, setiap layer berisi beberapa blok konvolusi, batch normalization, dan ReLU | Kelas `ResNet` dengan `layer1` sampai `layer4` | `models.py` baris 89 sampai 122 |
| Baseline Methods | ResNet-18 | `BasicBlock` dengan susunan blok [2, 2, 2, 2] | `models.py` baris 34 (`BasicBlock`), baris 125 (`ResNet18`) |
| Baseline Methods | ResNet-50 | `Bottleneck` dengan susunan blok [3, 4, 6, 3] | `models.py` baris 60 (`Bottleneck`), baris 129 (`ResNet50`) |
| Kode resmi (tidak ditulis di paper) | Penyesuaian ResNet untuk citra kecil 28x28 | `conv1` 3x3 stride 1 tanpa maxpool (berbeda dari ResNet ImageNet yang memakai 7x7 stride 2 dan maxpool) | `models.py` baris 95 |
| Kode resmi | Sambungan residual | `out += self.shortcut(x)`, shortcut konvolusi 1x1 bila dimensi berubah | `models.py` baris 56 dan 85 |
| Kode resmi | Kepala klasifikasi | Global average pooling lalu satu layer linear | `models.py` baris 101 dan 103 |
| Kode resmi | Model untuk input 224 | Memakai ResNet torchvision standar tanpa bobot pretrained, layer `fc` diganti sesuai jumlah kelas | `train.py` baris 84 sampai 95 (`build_model`, cabang `args.resize`) |

## 3. Fungsi loss

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Baseline Methods | *"we use cross entropy-loss"* | `nn.CrossEntropyLoss()` untuk multi-class, binary-class, dan ordinal regression | `train.py` baris 120 |
| Kode resmi | Tugas multi-label (ChestMNIST) | `nn.BCEWithLogitsLoss()` (binary cross entropy per label) | `train.py` baris 111 |

Persamaan yang diimplementasikan:

Cross entropy untuk $N$ sampel dan $C$ kelas, dengan $z$ adalah logit keluaran model:

$$\mathcal{L}_{CE} = -\frac{1}{N}\sum_{n=1}^{N}\log\frac{e^{z_{n,y_n}}}{\sum_{c=1}^{C}e^{z_{n,c}}}$$

Binary cross entropy untuk multi-label dengan $L$ label dan $\sigma$ fungsi sigmoid:

$$\mathcal{L}_{BCE} = -\frac{1}{NL}\sum_{n=1}^{N}\sum_{l=1}^{L}\left[y_{n,l}\log\sigma(z_{n,l}) + (1-y_{n,l})\log(1-\sigma(z_{n,l}))\right]$$

## 4. Pelatihan

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Baseline Methods | Batch size 128 | `--batch_size` default 128 | `train.py` baris 339 |
| Baseline Methods | Optimizer Adam | `torch.optim.Adam` | `train.py` baris 123 sampai 125 (`build_optimizer`) |
| Baseline Methods | Learning rate awal 0.001 | `--lr` default 0.001 | `train.py` baris 346 |
| Baseline Methods | Dilatih 100 epoch | `--num_epochs` default 100, perulangan epoch | `train.py` baris 336, baris 259 |
| Baseline Methods | *"delaying the learning rate by 0.1 after 50 and 75 epochs"* | `MultiStepLR(milestones=[50, 75], gamma=0.1)` dengan milestone = 0.5 dan 0.75 dari jumlah epoch | `train.py` baris 134 sampai 142 (`build_scheduler`), dipanggil baris 272 |
| Kode resmi | Satu langkah pelatihan | forward, hitung loss, `loss.backward()`, `optimizer.step()` | `train.py` baris 148 sampai 163 (`train_one_epoch`), baris 160 sampai 161 |

Jadwal learning rate yang dihasilkan untuk 100 epoch:

$$\eta(e) = \begin{cases}10^{-3} & 0 \le e < 50\\ 10^{-4} & 50 \le e < 75\\ 10^{-5} & 75 \le e < 100\end{cases}$$

## 5. Validasi dan pemilihan model

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Baseline Methods | *"with a simple early-stopping strategy on validation set"* | Setiap epoch model dievaluasi di validation set. Bobot dengan AUC validation tertinggi disimpan sebagai model terbaik. Pelatihan tetap berjalan sampai 100 epoch, sama dengan kode resmi | `train.py` baris 255, 280 sampai 282 |
| Kode resmi | Model terbaik disimpan | `best_model.pth` berisi `{"net": state_dict}` | `train.py` baris 286 |

## 6. Pengujian dan metrik

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Technical Validation, Evaluation | Area Under ROC Curve (AUC) dan Accuracy (ACC) sebagai metrik | `medmnist.Evaluator(data_flag, split).evaluate(y_score)` mengembalikan AUC dan ACC | `train.py` baris 167 sampai 185 (`evaluate`), baris 183 |
| Kode resmi | Skor prediksi | Softmax untuk multi-class / binary-class, sigmoid untuk multi-label | `train.py` baris 175 dan 179 |
| Kode resmi | Angka yang dilaporkan | Model terbaik (dari validation) dievaluasi sekali pada train, val, dan test | `train.py` baris 293 sampai 297 |
| Library `medmnist/evaluator.py` | Cara menghitung AUC dan ACC per jenis tugas | Lihat persamaan di bawah | fungsi `getAUC` dan `getACC` di library `medmnist` |

Cara `medmnist.Evaluator` menghitung metrik:

* **Multi-class / ordinal regression:** AUC adalah rerata AUC one-vs-rest dari setiap kelas. ACC memakai $\hat{y} = \arg\max_c p_c$.

$$\text{AUC} = \frac{1}{C}\sum_{c=1}^{C}\text{AUC}\left(\mathbb{1}[y=c],\ p_c\right), \qquad \text{ACC} = \frac{1}{N}\sum_{n=1}^{N}\mathbb{1}\left[\arg\max_c p_{n,c} = y_n\right]$$

* **Binary-class:** AUC dari skor kelas positif. ACC dengan ambang 0.5.
* **Multi-label:** AUC dan ACC dihitung per label (ACC dengan ambang 0.5) lalu dirata ratakan antar label.

## 7. Protokol agar hasil sebanding dengan paper

| Bagian paper | Isi paper | Implementasi | Lokasi |
|---|---|---|---|
| Background & Summary, Benchmark on Each Dataset | *"All benchmark experiments are repeated at least 3 times"*, angka yang dilaporkan adalah rerata minimal 3 percobaan | Argumen `--seed`, notebook menjalankan seed 0, 1, 2 | `train.py` baris 54 sampai 61 (`set_seed`), 191, 348. Notebook bagian 8 |
| Tabel 3 | Angka target AUC dan ACC test setiap subset 2D | Disalin ke kamus `PAPER` untuk menghitung capaian | `aggregate.py` baris 13 sampai 34 |
| Ketentuan tugas (bukan dari paper) | Capaian = hasil dibagi angka paper. Tercapai bila minimal 95% | Fungsi `status` dan kolom `capaian_auc`, `capaian_acc` | `aggregate.py` baris 37 sampai 62 |
| Kode resmi | Semua hasil tercatat | Setiap run menambah satu baris ke `output/results.csv`, riwayat per epoch ke `history.csv` | `train.py` baris 312 sampai 328 |

## 8. Perbedaan dengan kode resmi

| Kode resmi | Repositori ini | Pengaruh ke hasil |
|---|---|---|
| Metrik train, val, dan test dihitung setiap epoch (hanya untuk log) | Hanya val yang dihitung setiap epoch. Flag `--log_all` mengembalikan perilaku kode resmi (`train.py` baris 267) | Tidak ada. Pemilihan model tetap dari AUC validation |
| `tensorboardX.SummaryWriter` | `torch.utils.tensorboard.SummaryWriter` | Tidak ada, hanya logging |
| `resnet18(pretrained=False)` | `resnet18(weights=None)` | Tidak ada, nama argumen versi torchvision baru |
| `PIL.Image.NEAREST` | `InterpolationMode.NEAREST` | Tidak ada, nama konstanta versi baru |
| Seed tidak diatur | `--seed` mengatur seed Python, NumPy, PyTorch, dan urutan DataLoader | Hasil bisa diulang dan antar eksperimen sebanding |
| Satu transform untuk semua split | Transform train dan evaluasi dipisah agar augmentasi hanya untuk data latih | Tidak ada selama `--augment none` (default) |

## 9. Eksperimen tambahan (di luar paper)

Semua flag default mati, sehingga tanpa flag tambahan `train.py` menjalankan baseline paper.

| Anggota | Eksperimen | Flag | Lokasi |
|---|---|---|---|
| Anggota 1 | Augmentasi data | `--augment flip_rot / trivial / randaugment` | `train.py` baris 71 sampai 77 |
| Anggota 2 | Optimizer dan penjadwal learning rate | `--optimizer adam / adamw / sgd`, `--scheduler multistep / cosine / none` | `train.py` baris 123 sampai 142 |
| Anggota 3 | Loss dan regularisasi | `--label_smoothing`, `--weight_decay`, `--class_weighted` | `train.py` baris 107 sampai 120, 125 |
| Anggota 4 | Arsitektur | `--pretrained` (bobot ImageNet ke layer1 sampai layer4), `--dropout`, `--se` (blok Squeeze and Excitation), `--cbam` (Convolutional Block Attention Module: channel + spatial attention, posisi sama dengan SE, tidak bisa bersama `--se`) | `models.py` baris 20 sampai 31 (`SEBlock`), 35 sampai 77 (`ChannelAttention`, `SpatialAttention`, `CBAMBlock`), 102 sampai 103 dan 133 sampai 134 (attention sebelum penjumlahan shortcut), 156 (`dropout`), 187 (`load_imagenet_weights`). `train.py` baris 61 sampai 82 (`build_model`), 357 (`--cbam`). Notebook dan hasil: `experiments/exp4_arsitektur/` |

## 10. Cara menjalankan

```bash
pip install medmnist

# Baseline paper: ResNet-18, input 28, 3 seed
for s in 0 1 2; do
  python train.py --data_flag dermamnist --download --as_rgb --seed $s --exp baseline
done

# Baseline paper: ResNet-18, input 224
python train.py --data_flag dermamnist --download --as_rgb --resize --seed 0 --exp baseline_224

# Rekap hasil dan capaian terhadap Tabel 3
python aggregate.py --results ./output/results.csv
```

## 11. Hasil reproduksi

> Diisi setelah training selesai. Angka paper dari Tabel 3 (DermaMNIST). Ambang 95% untuk ResNet-18 (28): AUC ≥ 0,871 dan ACC ≥ 0,698.

| Subset | Model | AUC paper | AUC kami (rerata ± std) | ACC paper | ACC kami (rerata ± std) | Capaian ACC | Status |
|---|---|---|---|---|---|---|---|
| DermaMNIST | ResNet-18 (28) | 0,917 | | 0,735 | | | |
| DermaMNIST | ResNet-18 (224) | 0,920 | | 0,754 | | | |
