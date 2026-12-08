# -*- coding: utf-8 -*-
"""
PREDIKSI FOTO BARU (foto di luar data latih dan data uji)
=========================================================
Syarat: klasifikasi_cabai.py sudah pernah dijalankan (menghasilkan output/model_knn.npz).

Cara pakai (dari folder proyek, venv aktif):
  a) Taruh foto baru di folder  foto_baru/  lalu jalankan:
         python prediksi_foto_baru.py
  b) Atau sebut foto langsung:
         python prediksi_foto_baru.py foto_baru/cabai_x.jpg foto_baru/cabai_y.jpg

Proses ekstraksi fitur, normalisasi, dan KNN DIPANGGIL dari klasifikasi_cabai.py,
jadi caranya persis sama dengan saat melatih (tidak ada kode yang disalin).
"""

import sys
from pathlib import Path

import numpy as np

from klasifikasi_cabai import (BASE_DIR, FILE_MODEL, baca_dan_resize, ekstraksi_fitur,
                               normalisasi, prediksi_knn)

FOLDER_FOTO_BARU = BASE_DIR / "foto_baru"


def kumpulkan_foto(argumen):
    if argumen:
        return [Path(a) for a in argumen]
    FOLDER_FOTO_BARU.mkdir(exist_ok=True)
    return [p for p in sorted(FOLDER_FOTO_BARU.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]


def main():
    if not FILE_MODEL.exists():
        raise SystemExit("Model belum ada. Jalankan dulu:  python klasifikasi_cabai.py")

    model = np.load(FILE_MODEL, allow_pickle=False)
    X_latih, y_latih, nama_latih = model["X_latih"], model["y_latih"], model["nama_latih"]
    x_min, x_max, k = model["x_min"], model["x_max"], int(model["k"])

    daftar = kumpulkan_foto(sys.argv[1:])
    if not daftar:
        raise SystemExit(f"Tidak ada foto. Taruh foto di folder: {FOLDER_FOTO_BARU}")

    print(f"Model: {len(X_latih)} data latih, K = {k}, jarak Euclidean\n")
    for path in daftar:
        img = baca_dan_resize(path)
        if img is None:
            print(f"[{path.name}] gagal dibaca, dilewati.\n")
            continue
        x_mentah = ekstraksi_fitur(img)
        x = normalisasi(x_mentah, x_min, x_max)
        prediksi, urutan, jarak = prediksi_knn(x, X_latih, y_latih, k)

        print(f"Foto     : {path.name}")
        print(f"PREDIKSI : {prediksi.upper()}")
        for t, u in enumerate(urutan, start=1):
            print(f"  tetangga {t}: {nama_latih[u]:<24} kelas {y_latih[u]:<12} jarak {jarak[u]:.4f}")
        if np.any(x < -0.5) or np.any(x > 1.5):
            print("  Catatan: ada fitur yang jauh di luar rentang data latih; foto ini mungkin berbeda dari data latih.")
        print()


if __name__ == "__main__":
    main()
