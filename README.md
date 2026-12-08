# Klasifikasi Kesegaran Cabai Rawit Hijau dengan K-Nearest Neighbor

Proyek mata kuliah **Pengenalan Pola** (Teknik Informatika, UIN Sultan Syarif Kasim Riau).
Program mengklasifikasikan foto cabai rawit hijau ke dalam dua kelas, **segar** dan **tidak segar**,
memakai fitur warna (HSV) dan tekstur (LBP) dengan algoritma KNN yang ditulis manual (tanpa scikit-learn).

- Penulis: M. Luqmanul Hakim Al Wafa
- Dosen pengampu: Fitri Insani, S.T., M.Kom.

## Ringkasan metode

1. Baca foto, ubah ke RGB, ubah ukuran menjadi 128 × 128 piksel.
2. Ekstraksi **16 fitur** dari seluruh piksel (tanpa segmentasi):
   - Warna HSV (6 fitur): rata-rata dan simpangan baku kanal H, S, dan V.
   - Tekstur LBP (10 fitur): histogram LBP *uniform* (P = 8, R = 1), 9 kategori pola seragam + 1 kategori tidak seragam.
3. Bagi data 80 : 20 **per kelas** (`SEED = 42`): 44 data latih, 12 data uji.
4. Normalisasi min-max; nilai minimum dan maksimum hanya dari data latih.
5. KNN: jarak Euclidean, **K = 3**, suara mayoritas.
6. Evaluasi pada data uji: akurasi, presisi, *recall*, *F1-score*, dan matriks konfusi (kelas positif: segar).

## Struktur folder

```
.
├── dataset_cabai/
│   ├── segar/              28 foto
│   └── tidak_segar/        28 foto
├── klasifikasi_cabai.py    program utama
├── prediksi_foto_baru.py   memprediksi foto baru memakai model hasil program utama
├── jalankan_semua.sh       menjalankan program utama + menyimpan log eksekusi
├── requirements.txt
└── output/                 dibuat otomatis
    ├── hasil_klasifikasi.xlsx
    ├── gambar/
    ├── model_knn.npz
    └── log_eksekusi.txt
```

## Cara menjalankan

Membutuhkan Python 3.10 atau lebih baru.

```bash
# 1. Buat dan aktifkan lingkungan virtual
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Pasang paket
pip install -r requirements.txt

# 3. Jalankan (hasil dan log tersimpan di folder output/)
bash jalankan_semua.sh
# atau tanpa log:  python klasifikasi_cabai.py
```

Memprediksi foto baru (opsional, setelah langkah 3): taruh foto di folder `foto_baru/`, lalu

```bash
python prediksi_foto_baru.py
# atau:  python prediksi_foto_baru.py foto_baru/cabai_x.jpg
```

## Hasil

Pada 12 data uji (6 segar, 6 tidak segar), seluruh foto terklasifikasi benar:
TP = 6, FN = 0, FP = 0, TN = 6, sehingga akurasi, presisi, *recall*, dan *F1-score* = 1,00.
Rincian per foto ada di `output/hasil_klasifikasi.xlsx`, bukti eksekusi di `output/log_eksekusi.txt`.

## Data

- 56 foto cabai rawit hijau, satu cabai per foto, latar kertas HVS putih.
- Kamera ponsel Redmi 9C, jarak sekitar 30 cm, di luar ruangan (cahaya matahari alami), 12–21 Oktober 2026.
- Label ditentukan sendiri berdasarkan warna, kekencangan, dan lama penyimpanan (tidak segar: sekitar 5 hari pada suhu ruang).

## Keterbatasan

- Data uji hanya 12 foto, sehingga akurasi 100% belum menjamin kinerja pada foto baru.
- Fitur dihitung dari seluruh foto tanpa segmentasi, jadi kertas latar ikut memengaruhi fitur warna.
- Foto kedua kelas tidak tersebar merata pada hari pemotretan, sehingga perbedaan cahaya dapat ikut memengaruhi hasil.
- Tidak ada data validasi terpisah; K = 3 ditetapkan sejak awal.

## Lisensi

Belum ditentukan (proyek tugas kuliah).
