# Laporan Eksperimen Anggota 4: Definisi Model ResNet dan Modifikasi Arsitektur

- **Peran**: Anggota 4 (definisi model ResNet dan fungsi pendukungnya, serta sumbu eksperimen modifikasi arsitektur)
- **Branch**: `exp4-arsitektur`
- **Modul utama**: [`src/models.py`](../../src/models.py), dipanggil dari `build_model` di [`src/train.py`](../../src/train.py)
- **Dataset**: DermaMNIST (HAM10000, 7 kelas, input `3 x 28 x 28`, split resmi `7.007` train / `1.003` val / `2.005` test)
- **Model dan target paper**: ResNet-18 (28x28), *MedMNIST v2* Tabel 3: **AUC = 0.917**, **ACC = 0.735** (ambang 95%: AUC >= 0.871, ACC >= 0.698)
- **Lingkungan**: Google Colab, GPU T4. Notebook ter-eksekusi: [`run_exp4_colab.ipynb`](./run_exp4_colab.ipynb)

---

## 1. Bagian Reproduksi: Definisi Model (`src/models.py`)

Model mengikuti kode resmi *MedMNIST/experiments* (`MedMNIST2D/models.py`, diadaptasi dari `kuangliu/pytorch-cifar`). Semua tambahan eksperimen default **mati**, sehingga tanpa flag, model identik dengan kode resmi.

| Komponen | Implementasi | Alasan |
|---|---|---|
| Stem | `conv1` 3x3 stride 1, **tanpa maxpool** | Input 28x28 terlalu kecil untuk stem ImageNet (7x7 stride 2 + maxpool) yang memperkecil citra 4x di awal |
| Residual block | `BasicBlock` (2 konvolusi 3x3 + BatchNorm + ReLU), susunan `[2, 2, 2, 2]` | Definisi ResNet-18 (He et al., 2016) |
| Shortcut | Identitas, atau konvolusi 1x1 + BatchNorm bila ukuran/channel berubah | `out += self.shortcut(x)` adalah inti residual learning |
| Ukuran feature map | 28 → 28 (`layer1`) → 14 → 7 → 4 (`layer4`) | Stride 2 di awal `layer2`, `layer3`, dan `layer4` |
| Kepala klasifikasi | Global average pooling → `nn.Linear(512, 7)` | Sama dengan kode resmi |
| Input 224 (`--resize`) | ResNet-18 torchvision standar, `fc` diganti 7 kelas | Jalur paper untuk resolusi 224 |

Jumlah parameter baseline: **11.172.423** (11,17 M).

---

## 2. Sumbu Eksperimen: Modifikasi Arsitektur

### 2.1 Mengapa arsitektur perlu diuji

ResNet-18 di paper adalah baseline umum yang dipakai sama untuk 12 dataset, bukan model yang disetel untuk citra kulit. DermaMNIST memiliki tiga karakter yang menjadi dasar hipotesis eksperimen ini:

1. **Data sedikit dibanding kapasitas model.** Ada 7.007 citra latih untuk 11,17 M parameter.
2. **Overfitting sangat dini.** Baseline mencapai val AUC terbaik pada epoch 9 sampai 12 (data Anggota 1).
3. **Pembeda kelas halus.** Kelas dibedakan oleh warna, tekstur, dan pola pigmen.

Setiap variasi menguji satu hipotesis. Hanya satu faktor yang diubah, dan faktor lain sama persis dengan baseline: CrossEntropyLoss, Adam lr 0.001, MultiStepLR `[50, 75]`, 100 epoch, batch 128, tanpa augmentasi, dan seed yang sama.

| Variasi | Flag | Yang diubah | Hipotesis |
|---|---|---|---|
| Baseline | (tanpa flag) | - | Acuan reproduksi. Memakai ulang `exp1_baseline` karena pengaturannya identik |
| Pretrained ImageNet | `--pretrained` | Bobot awal `layer1` sampai `layer4` disalin dari ResNet-18 ImageNet (`conv1` dan `linear` tetap acak) | Data terlalu sedikit untuk belajar fitur dari nol, sehingga fitur umum dari ImageNet membantu |
| Squeeze-and-Excitation | `--se` | Blok SE (reduction 16) di setiap residual block, sebelum penjumlahan shortcut | Tidak semua channel fitur sama penting, sehingga model perlu memberi bobot channel per citra |
| CBAM | `--cbam` | Channel attention + spatial attention di posisi yang sama dengan SE | Selain *fitur apa*, model juga perlu tahu *lokasi mana* yang penting (lesi vs kulit sekitar) |
| Dropout | `--dropout 0.5` | `nn.Dropout(0.5)` antara global average pooling dan `linear` | Overfitting terjadi di lapisan klasifikasi |

### 2.2 Implementasi CBAM (kode baru)

CBAM (Woo et al., ECCV 2018) ditambahkan sebagai tiga kelas di `src/models.py`:

```python
class ChannelAttention(nn.Module):      # "fitur apa" yang penting
    # avg-pool dan max-pool -> MLP bersama (C -> C/16 -> C) -> dijumlah -> sigmoid -> kalikan per channel

class SpatialAttention(nn.Module):      # "di mana" yang penting
    # rerata dan maksimum antar channel -> konvolusi 7x7 (2 -> 1 channel) -> sigmoid -> kalikan per piksel

class CBAMBlock(nn.Module):
    def forward(self, x):
        return self.spatial(self.channel(x))
```

Keputusan desain agar perbandingan SE vs CBAM adil:

- **Posisi sama dengan SE**, yaitu setelah BatchNorm terakhir di dalam block dan sebelum `out += self.shortcut(x)`.
- **Lebar MLP sama dengan SE** (`max(C // 16, 4)`), sehingga tambahan parameternya hampir sama.
- `--se` dan `--cbam` **tidak bisa aktif bersamaan** (memunculkan `ValueError`), supaya tetap satu faktor per eksperimen.
- Modul yang tidak aktif berupa `nn.Identity()` tanpa parameter, sehingga `state_dict` baseline tidak berubah.

Untuk mencatat flag baru, `train.py` mendapat kolom `cbam` di `results.csv`. Fungsi `append_result` menulis ulang header bila file lama belum punya kolom tersebut, sehingga hasil dari kode lama dan kode baru tetap bisa digabung.

### 2.3 Jumlah parameter dan waktu pelatihan

Sumber: [`parameter_exp4.csv`](./parameter_exp4.csv) dan log notebook (Colab T4, 100 epoch).

| Variasi | Parameter | Tambahan | Waktu per run |
|---|---|---|---|
| Baseline | 11.172.423 | - | ±10 menit (dari timestamp exp1) |
| Pretrained | 11.172.423 | 0 | 10,3 sampai 10,4 menit |
| SE | 11.261.503 | +89.080 (+0,80%) | 11,0 menit |
| CBAM | 11.262.287 | +89.864 (+0,80%) | 12,9 menit |
| Dropout 0.5 | 11.172.423 | 0 | 10,5 menit |

CBAM hanya menambah 784 parameter dibanding SE (konvolusi spasial 7x7x2 di 8 block), tetapi sekitar 17% lebih lambat dari SE. Penyebabnya, setiap block menjalankan lebih banyak operasi kecil (pooling, concat, konvolusi, sigmoid).

Bobot ImageNet berhasil dimuat ke **114 tensor** (`layer1` sampai `layer4`, termasuk statistik BatchNorm), sesuai log `==> Bobot ImageNet dimuat ke 114 tensor`.

---

## 3. Cara Menjalankan

Gunakan notebook [`run_exp4_colab.ipynb`](./run_exp4_colab.ipynb). Notebook ini meng-clone branch `exp4-arsitektur`, menulis hasil ke Google Drive, dan melewati run yang sudah selesai bila sesi putus. Perintah setara dari root repositori:

```bash
for s in 0 1 2; do
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --exp exp4_pretrained --run exp4_pretrained_seed$s --pretrained
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --exp exp4_se         --run exp4_se_seed$s         --se
  python src/train.py --data_flag dermamnist --download --as_rgb --seed $s --exp exp4_cbam       --run exp4_cbam_seed$s       --cbam
done
python src/train.py --data_flag dermamnist --download --as_rgb --seed 0 --exp exp4_dropout --run exp4_dropout_seed0 --dropout 0.5

python src/aggregate.py --results experiments/exp4_arsitektur/hasil_exp4_per_seed.csv \
                        --save experiments/exp4_arsitektur/hasil_exp4_3seed.csv
```

Dropout hanya dijalankan dengan 1 seed karena keterbatasan waktu GPU. Dokumen pembagian tugas mengizinkan penyaringan dengan 1 seed.

---

## 4. Hasil Eksperimen

Sumber: [`hasil_exp4_3seed.csv`](./hasil_exp4_3seed.csv), [`hasil_exp4_per_seed.csv`](./hasil_exp4_per_seed.csv), dan log mentah [`results.csv`](./results.csv).

### 4.1 Rekap rerata ± simpangan baku

| Eksperimen | n seed | Test AUC | Test ACC | Δ AUC vs baseline | Δ ACC vs baseline | Capaian AUC | Capaian ACC | Status |
|---|---|---|---|---|---|---|---|---|
| `exp1_baseline` | 3 | 0.9151 ± 0.0023 | 0.7433 ± 0.0055 | - | - | 99,79% | 101,13% | Tercapai |
| `exp4_pretrained` | 3 | 0.9141 ± 0.0081 | **0.7491 ± 0.0136** | -0.0009 | **+0.0058** | 99,69% | 101,92% | Tercapai |
| `exp4_se` | 3 | 0.9143 ± 0.0025 | 0.7455 ± 0.0076 | -0.0008 | +0.0022 | 99,70% | 101,42% | Tercapai |
| `exp4_cbam` | 3 | 0.9120 ± 0.0072 | 0.7254 ± 0.0371 | -0.0031 | -0.0180 | 99,45% | 98,69% | Tercapai |
| `exp4_dropout` | 1 | **0.9225** | 0.7401 | **+0.0074** | -0.0032 | 100,60% | 100,70% | Tercapai |

![Test AUC dan ACC per variasi](./grafik_test_exp4.png)

### 4.2 Rincian per seed

| Run | Seed | Best epoch | Val AUC | Val ACC | Test AUC | Test ACC |
|---|---|---|---|---|---|---|
| `exp1_baseline` | 0 | 9 | 0.9245 | 0.7537 | 0.9124 | 0.7397 |
| `exp1_baseline` | 1 | 9 | 0.9238 | 0.7607 | 0.9165 | 0.7496 |
| `exp1_baseline` | 2 | 12 | 0.9257 | 0.7787 | 0.9163 | 0.7406 |
| `exp4_pretrained` | 0 | 4 | 0.9297 | 0.7567 | 0.9235 | 0.7526 |
| `exp4_pretrained` | 1 | 8 | 0.9208 | 0.7517 | 0.9092 | 0.7342 |
| `exp4_pretrained` | 2 | 29 | 0.9225 | 0.7607 | 0.9096 | 0.7606 |
| `exp4_se` | 0 | 7 | 0.9253 | 0.7637 | 0.9171 | 0.7536 |
| `exp4_se` | 1 | 6 | 0.9261 | 0.7478 | 0.9129 | 0.7387 |
| `exp4_se` | 2 | 4 | 0.9215 | 0.7527 | 0.9128 | 0.7441 |
| `exp4_cbam` | 0 | 6 | 0.9270 | 0.7587 | 0.9132 | 0.7426 |
| `exp4_cbam` | 1 | 6 | 0.9294 | 0.7448 | 0.9185 | 0.7506 |
| `exp4_cbam` | 2 | 2 | 0.9200 | 0.6939 | 0.9043 | 0.6828 |
| `exp4_dropout` | 0 | 13 | 0.9256 | 0.7268 | 0.9225 | 0.7401 |

Selisih test terhadap baseline **pada seed yang sama**:

| Variasi | Δ AUC (seed 0 / 1 / 2) | Δ ACC (seed 0 / 1 / 2) |
|---|---|---|
| Pretrained | +0.0112 / -0.0073 / -0.0067 | +0.0130 / -0.0155 / +0.0200 |
| SE | +0.0047 / -0.0036 / -0.0035 | +0.0140 / -0.0110 / +0.0035 |
| CBAM | +0.0009 / +0.0019 / -0.0120 | +0.0030 / +0.0010 / -0.0579 |
| Dropout | +0.0101 / - / - | +0.0005 / - / - |

### 4.3 Kurva pelatihan (seed 0)

![Train loss dan val AUC seed 0](./kurva_exp4_seed0.png)

---

## 5. Analisis

### 5.1 Temuan utama: modifikasi arsitektur tidak memberi peningkatan yang konsisten

Semua variasi tetap **Tercapai** (≥ 95% angka paper), tetapi tidak ada yang mengungguli baseline secara konsisten. Selisih rerata AUC pretrained, SE, dan CBAM (-0.0008 sampai -0.0031) lebih kecil dari simpangan baku antar seed. Arah selisih per seed juga berganti-ganti, misalnya pretrained naik di seed 0 tetapi turun di seed 1 dan 2. Dengan 3 seed, perbedaan ini **tidak bisa dibedakan dari variasi acak**.

Hasil ini kontras dengan eksperimen Anggota 1: semua augmentasi menaikkan AUC sekitar +0.011 sampai +0.015 secara konsisten di ketiga seed. Artinya, **hambatan utama pada DermaMNIST ada di sisi data (jumlah dan keragaman citra latih), bukan di sisi kapasitas atau mekanisme attention model.** Menambah kemampuan model tanpa menambah keragaman data tidak membantu, karena model memang sudah mampu menghafal data latih.

### 5.2 Bukti overfitting: train loss mencapai nol, puncak val AUC sangat dini

Dari kurva seed 0, **train loss semua variasi turun ke sekitar 0 sebelum epoch 50**, sedangkan val AUC mencapai puncak di 15 epoch pertama, lalu turun dan stabil di nilai lebih rendah setelah learning rate diturunkan di epoch 50. Model sudah menghafal data latih jauh sebelum pelatihan selesai.

Best epoch (val AUC tertinggi) per variasi:

| Variasi | Best epoch (seed 0 / 1 / 2) | Dibanding baseline (9 / 9 / 12) |
|---|---|---|
| SE | 7 / 6 / 4 | lebih awal |
| CBAM | 6 / 6 / 2 | lebih awal |
| Pretrained | 4 / 8 / 29 | umumnya lebih awal, tidak konsisten |
| Dropout | 13 | sedikit lebih lambat |

Modul attention (SE dan CBAM) membuat model **mencapai puncak lebih cepat**, bukan lebih lambat. Ini sesuai dengan sifatnya: attention menambah fleksibilitas model untuk mencocokkan data latih, bukan meregularisasi. Sebaliknya, augmentasi (Anggota 1) menunda best epoch ke 24 sampai 50.

### 5.3 Pretrained ImageNet: ACC tertinggi, tetapi paling tidak stabil

- Rerata ACC tertinggi (0.7491, +0.0058), tetapi AUC turun sedikit (-0.0009), dan simpangan baku AUC (0.0081) **3,5 kali** baseline (0.0023).
- Kurva train loss pretrained turun **paling cepat**. Bobot ImageNet memang mempercepat konvergensi, tetapi juga mempercepat penghafalan, sehingga puncak val AUC muncul di epoch 4 (seed 0).
- Bukti bahwa fitur ImageNet tidak langsung cocok: pada uji cepat 1 epoch (seed 0, pengaturan sama untuk semua variasi), model pretrained mencapai test AUC **0.754**. Model dari nol mencapai sekitar **0.79** (SE 0.793, CBAM 0.793, dropout 0.797).

Penyebab yang paling mungkin:

1. **Skala tidak cocok.** Di ImageNet, `layer1` menerima feature map 56x56 hasil stem 7x7 + maxpool dari citra 224x224. Di sini `layer1` langsung menerima 28x28 dari `conv1` 3x3 yang **acak**. Filter pretrained melihat pola dengan skala dan statistik yang berbeda dari saat dilatih.
2. **Domain berbeda.** Foto alam (ImageNet) berbeda dengan citra dermatoskop 28x28. Temuan ini sejalan dengan Raghu et al. (NeurIPS 2019) yang menunjukkan manfaat transfer learning ImageNet ke citra medis sering kecil.
3. **Normalisasi berbeda.** Input dinormalisasi `mean=0.5, std=0.5` sesuai kode resmi, bukan statistik ImageNet.

### 5.4 SE vs CBAM: attention spasial tidak menambah manfaat

- **SE praktis netral**: AUC -0.0008, ACC +0.0022. Simpangan baku AUC-nya (0.0025) sama stabilnya dengan baseline. Pembobotan ulang channel tidak menambah informasi baru, karena fitur warna dan tekstur sudah tertangkap oleh konvolusi biasa.
- **CBAM tidak lebih baik dari SE** (AUC 0.9120 vs 0.9143), padahal parameternya hampir sama dan waktunya 17% lebih lama. Hipotesis "attention spasial membantu fokus ke lesi" **tidak terbukti**. Penjelasan yang masuk akal:
  - Feature map sangat kecil (7x7 di `layer3`, 4x4 di `layer4`). Kernel spasial 7x7 pada peta 4x4 sebagian besar mengenai padding, sehingga hampir tidak bisa membedakan lokasi.
  - Pada DermaMNIST, lesi biasanya sudah memenuhi sebagian besar citra hasil crop dan resize, sehingga ruang untuk "memilih lokasi" terbatas.
- **CBAM seed 2 adalah kasus khusus.** Run ini memilih checkpoint epoch 2 (val AUC tertinggi 0.9200), tetapi pada epoch itu val ACC hanya 0.694 dan test ACC 0.683. Angka ini dekat dengan proporsi kelas mayoritas nevus (sekitar 67% data HAM10000), jadi model saat itu hampir selalu menebak "nevus". Ini akibat **pemilihan model berdasarkan AUC**: AUC mengukur urutan skor, bukan ketepatan argmax, sehingga checkpoint dengan AUC tinggi belum tentu ber-ACC tinggi. Run ini tidak dibuang karena protokol paper memilih model dari val AUC. Tanpa seed 2, CBAM mencapai AUC 0.9159 dan ACC 0.7466, setara baseline. Kesimpulan "CBAM tidak lebih baik" tetap berlaku.

### 5.5 Dropout: sinyal positif, tetapi baru 1 seed

- Dropout memberi **AUC tertinggi** (0.9225). Dibanding baseline pada seed yang sama (seed 0), AUC naik +0.0101, sedangkan ACC hampir sama (+0.0005). Nilai 0.9225 juga berada di luar rentang AUC baseline (0.9124 sampai 0.9165).
- Kurva seed 0 menunjukkan efek regularisasi yang terlihat. **Train loss dropout turun paling lambat**, best epoch bergeser ke 13 (baseline seed 0: 9), dan selisih val-test AUC paling kecil (0.0031 vs baseline rata-rata 0.0096).
- Ini mendukung hipotesis bahwa sebagian overfitting terjadi di lapisan klasifikasi. Namun karena **baru 1 seed**, hasil ini belum bisa disimpulkan. Perlu 3 seed untuk memastikannya.

### 5.6 Kesimpulan

1. Model reproduksi (`src/models.py`) mengikuti kode resmi. Baseline dan semua variasi tetap **Tercapai** (capaian AUC 99,45% sampai 100,60%, ACC 98,69% sampai 101,92%).
2. **Pretrained, SE, dan CBAM tidak meningkatkan kinerja secara konsisten** pada DermaMNIST 28x28. Selisihnya berada di dalam variasi antar seed.
3. **Dropout 0.5 menunjukkan sinyal paling menjanjikan** (AUC +0.0101 pada seed 0), tetapi perlu 3 seed.
4. Dibanding augmentasi data (Anggota 1), modifikasi arsitektur jauh kurang efektif. Pada dataset kecil seperti DermaMNIST, menambah keragaman data lebih penting daripada menambah mekanisme pada model.

### 5.7 Keterbatasan

- Dropout hanya 1 seed. Nilai p hanya diuji satu (0.5).
- Tiga seed tidak cukup untuk uji signifikansi statistik.
- Pretrained hanya diuji pada input 28. Pada input 224 (`--resize`), stem ImageNet asli ikut dipakai sehingga skalanya cocok, tetapi ukuran input juga berubah (dua faktor), sehingga tidak dijalankan.
- Semua variasi dijalankan tanpa augmentasi, sesuai aturan satu faktor. Kombinasi dengan augmentasi terbaik dari Anggota 1 belum diuji.

---

## 6. Poin Penjelasan Kode untuk Presentasi dan Tanya Jawab

1. **Mengapa `conv1` 3x3 stride 1 tanpa maxpool?** Stem ImageNet memperkecil citra 4x di awal. Pada input 28x28, `layer4` akan tinggal 1x1. Versi kode resmi mempertahankan resolusi 28 → 14 → 7 → 4. Ini bagian reproduksi, bukan eksperimen.
2. **Bagaimana bobot ImageNet dimuat ke model yang berbeda bentuk?** `load_imagenet_weights` hanya menyalin tensor yang namanya diawali `layer` dan bentuknya cocok. Nama `downsample` di torchvision diganti `shortcut`. `conv1` (7x7 vs 3x3) dan `fc` (1000 vs 7 kelas) tidak disalin, sehingga totalnya 114 tensor.
3. **Apa beda SE dan CBAM?** SE hanya menjawab "channel mana yang penting" lewat global average pooling dan MLP. CBAM menambah max pooling di attention channel, lalu attention spasial (konvolusi 7x7 atas rerata dan maksimum antar channel) untuk menjawab "lokasi mana yang penting".
4. **Mengapa attention diletakkan sebelum penjumlahan shortcut?** Mengikuti paper SE dan CBAM: yang dikalibrasi adalah cabang residual, sedangkan jalur shortcut (identitas) tetap utuh agar aliran gradien tidak terganggu.
5. **Mengapa dropout hanya sebelum `linear`?** Itu posisi standar (AlexNet, VGG, EfficientNet). Di dalam block konvolusi sudah ada BatchNorm, dan dropout sebelum BatchNorm diketahui mengganggu statistiknya.
6. **Mengapa baseline memakai hasil Anggota 1?** Pengaturannya identik (tanpa augmentasi, pretrained/dropout/SE/CBAM mati, seed 0 sampai 2), sehingga menjalankannya ulang hanya membuang waktu GPU.
7. **Mengapa hasil eksperimen tidak naik, padahal metodenya terkenal?** SE, CBAM, dan pretrained dirancang dan diuji pada citra besar (224x224) dengan data banyak. Pada citra 28x28 dengan 7 ribu data, masalah utamanya adalah overfitting, dan ketiga modifikasi itu tidak mengatasinya.

---

## Referensi

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. *CVPR*.
- Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). CBAM: Convolutional Block Attention Module. *ECCV*.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*.
- Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding Transfer Learning for Medical Imaging. *NeurIPS*.
- Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
