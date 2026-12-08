# -*- coding: utf-8 -*-
"""
KLASIFIKASI KESEGARAN CABAI RAWIT HIJAU DENGAN K-NEAREST NEIGHBOR (KNN)
=======================================================================
Cara menjalankan (dari folder proyek, venv aktif):
    python klasifikasi_cabai.py

Alur:
  1. Baca foto -> RGB -> resize 128x128
  2. Ekstraksi 16 fitur dari SEMUA piksel (tanpa segmentasi)
       Warna  (HSV, 6 fitur) : mean dan std dari H, S, V
       Tekstur (LBP, 10 fitur): histogram LBP uniform 10 kategori
  3. Bagi data latih : uji = 80 : 20 (per kelas)
  4. Normalisasi min-max (min dan max diambil dari data latih saja)
  5. KNN (K = 3, jarak Euclidean) ditulis manual
  6. Evaluasi pada data uji
  7. Simpan: Excel hasil, gambar untuk laporan, dan model untuk prediksi_foto_baru.py

Struktur folder yang diharapkan:
    proyek_klasifikasi_cabai/
        dataset_cabai/segar/*.jpg
        dataset_cabai/tidak_segar/*.jpg
        klasifikasi_cabai.py
        prediksi_foto_baru.py
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")                     # grafik disimpan ke file, tidak membuka jendela
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# =====================================================================
# KONFIGURASI (semua angka penting ada di sini)
# =====================================================================
BASE_DIR       = Path(__file__).resolve().parent          # folder tempat file .py ini berada
FOLDER_DATASET = BASE_DIR / "dataset_cabai"
FOLDER_OUTPUT  = BASE_DIR / "output"
FOLDER_GAMBAR  = FOLDER_OUTPUT / "gambar"
FILE_EXCEL     = FOLDER_OUTPUT / "hasil_klasifikasi.xlsx"
FILE_MODEL     = FOLDER_OUTPUT / "model_knn.npz"

KELAS          = ["segar", "tidak_segar"]
UKURAN_GAMBAR  = (128, 128)               # (lebar, tinggi) setelah resize
PORSI_UJI      = 0.2                      # 20% data uji, 80% data latih
SEED           = 42                       # mengunci pembagian data agar selalu sama
K              = 3                        # jumlah tetangga terdekat

# Patch kecil untuk perhitungan manual di Excel (indeks mulai dari 0, pada gambar 128x128)
PATCH_BARIS    = 69                       # baris pertama patch (y)
PATCH_KOLOM    = 62                       # kolom pertama patch (x)
UKURAN_PATCH   = 5                        # 5 x 5 = 25 piksel -> baris 62..66, kolom 62..66

# Foto yang dijabarkan langkah demi langkah untuk Excel manual.
# None = otomatis memakai data uji pertama. Atau isi nama file data uji, misal "segar_12.jpg"
FOTO_SAMPEL    = "IMG_20261016_095936.jpg"

# Nama 16 fitur, urutannya = urutan kolom pada vektor fitur
NAMA_LBP   = [f"LBP_kat{i}" for i in range(9)] + ["LBP_kat9_tidak_seragam"]
NAMA_FITUR = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std"] + NAMA_LBP

# Urutan 8 tetangga LBP (dy, dx) dengan y ke bawah, x ke kanan:
# kanan, kanan-atas, atas, kiri-atas, kiri, kiri-bawah, bawah, kanan-bawah
TETANGGA_LBP = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]
NAMA_ARAH    = ["kanan", "kanan-atas", "atas", "kiri-atas", "kiri", "kiri-bawah", "bawah", "kanan-bawah"]


# =====================================================================
# 1. PRAPROSES
# =====================================================================
def baca_dan_resize(path):
    """Baca foto (BGR bawaan OpenCV) -> RGB -> resize 128x128. None jika file rusak."""
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(img_rgb, UKURAN_GAMBAR)           # interpolasi bilinear (bawaan OpenCV)


# =====================================================================
# 2. EKSTRAKSI FITUR
# =====================================================================
def kategori_lbp_uniform(gray):
    """
    LBP uniform klasik 3x3 (P=8, R=1) untuk setiap piksel DALAM gambar (tepi 1 piksel dilewati
    karena tidak punya 8 tetangga lengkap). Hasil: array kategori 0..9.

    Aturan untuk satu piksel dengan nilai tengah g_c dan 8 tetangga g_p:
      bit_p = 1 jika g_p >= g_c, selain itu 0
      U     = jumlah perubahan bit 0<->1 pada urutan melingkar b0,b1,...,b7 (b7 dibandingkan b0)
      jika U <= 2 : kategori = jumlah bit 1 (0..8)   -> pola "seragam"
      jika U  > 2 : kategori = 9                      -> pola "tidak seragam"
    """
    g = gray.astype(np.int16)
    tinggi, lebar = g.shape
    tengah = g[1:tinggi - 1, 1:lebar - 1]
    bit = []
    for dy, dx in TETANGGA_LBP:
        tetangga = g[1 + dy:tinggi - 1 + dy, 1 + dx:lebar - 1 + dx]
        bit.append((tetangga >= tengah).astype(np.int8))
    bit = np.stack(bit, axis=0)                                   # bentuk (8, tinggi-2, lebar-2)
    transisi = np.sum(bit != np.roll(bit, -1, axis=0), axis=0)    # |b_p - b_(p+1)|, melingkar
    jumlah_satu = bit.sum(axis=0)
    return np.where(transisi <= 2, jumlah_satu, 9)


def ekstraksi_fitur(img_rgb):
    """1 foto RGB 128x128 -> vektor 16 fitur (semua piksel dipakai)."""
    # ---------- A. WARNA: HSV (skala OpenCV: H 0-179, S 0-255, V 0-255) ----------
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    H = hsv[:, :, 0].astype(np.float64).ravel()
    S = hsv[:, :, 1].astype(np.float64).ravel()
    V = hsv[:, :, 2].astype(np.float64).ravel()
    # std populasi (dibagi N). Di Excel: =AVERAGE(...) dan =STDEV.P(...)
    warna = [H.mean(), H.std(), S.mean(), S.std(), V.mean(), V.std()]

    # ---------- B. TEKSTUR: histogram LBP uniform dari grayscale ----------
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kategori = kategori_lbp_uniform(gray)
    cacah = np.bincount(kategori.ravel(), minlength=10)           # jumlah piksel per kategori
    hist_lbp = cacah / kategori.size                              # proporsi (jumlah = 1)

    return np.concatenate([warna, hist_lbp])


# =====================================================================
# 3. PEMBAGIAN DATA, 4. NORMALISASI, 5. KNN
# =====================================================================
def bagi_data(label):
    """Bagi 80:20 PER KELAS dengan acak bersemai (SEED). Mengembalikan array 'latih'/'uji'."""
    rng = np.random.default_rng(SEED)
    peran = np.array(["latih"] * len(label), dtype=object)
    for kelas in KELAS:
        idx = np.where(label == kelas)[0]
        acak = rng.permutation(idx)
        n_uji = max(1, int(round(len(idx) * PORSI_UJI)))
        peran[acak[:n_uji]] = "uji"
    return peran


def hitung_minmax(X_latih):
    """Min, max, dan rentang tiap fitur dari DATA LATIH. Rentang 0 diganti 1 (hindari bagi nol)."""
    x_min = X_latih.min(axis=0)
    x_max = X_latih.max(axis=0)
    rentang = x_max - x_min
    rentang[rentang == 0] = 1.0
    return x_min, x_max, rentang


def normalisasi(X, x_min, x_max):
    """Min-max: x' = (x - min) / (max - min)."""
    rentang = x_max - x_min
    rentang = np.where(rentang == 0, 1.0, rentang)
    return (X - x_min) / rentang


def hitung_jarak(x, X_latih):
    """Jarak Euclidean dari satu data x ke SEMUA baris X_latih."""
    return np.sqrt(np.sum((X_latih - x) ** 2, axis=1))


def prediksi_knn(x, X_latih, y_latih, k):
    """
    KNN manual.
      1) hitung jarak ke semua data latih
      2) ambil k jarak terkecil
      3) voting: kelas terbanyak menang (k ganjil, 2 kelas -> tidak pernah seri)
    Mengembalikan (prediksi, indeks_tetangga_terurut_k, jarak_ke_semua).
    """
    jarak = hitung_jarak(x, X_latih)
    urutan = np.argsort(jarak, kind="stable")[:k]
    kelas_tetangga = y_latih[urutan]
    nilai, jumlah = np.unique(kelas_tetangga, return_counts=True)
    prediksi = nilai[np.argmax(jumlah)]
    return prediksi, urutan, jarak


# =====================================================================
# 6. JEJAK SATU FOTO SAMPEL (bahan Excel perhitungan manual)
# =====================================================================
def jejak_patch(img_rgb):
    """Nilai-nilai antara pada patch 5x5 untuk dijabarkan di Excel manual."""
    r0, c0, n = PATCH_BARIS, PATCH_KOLOM, UKURAN_PATCH
    irisan = (slice(r0, r0 + n), slice(c0, c0 + n))

    rgb = img_rgb[irisan]                                              # (5,5,3)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[irisan]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)[irisan]           # (5,5)

    H, S, V = [hsv[:, :, i].astype(np.float64).ravel() for i in range(3)]
    momen = [H.mean(), H.std(), S.mean(), S.std(), V.mean(), V.std()]

    # LBP: 9 piksel bagian dalam patch (yang punya 8 tetangga lengkap di dalam patch)
    kat_vektor = kategori_lbp_uniform(gray)                            # (3,3)
    rincian = []
    g = gray.astype(int)
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            gc = g[r, c]
            gp = [g[r + dy, c + dx] for dy, dx in TETANGGA_LBP]
            bit = [1 if v >= gc else 0 for v in gp]
            U = sum(abs(bit[p] - bit[(p + 1) % 8]) for p in range(8))
            jumlah = sum(bit)
            kat = jumlah if U <= 2 else 9
            assert kat == kat_vektor[r - 1, c - 1], "LBP rinci tidak cocok dengan LBP vektor!"
            rincian.append([r0 + r, c0 + c, gc] + gp + bit + [U, jumlah, kat])
    kolom_rinci = (["y", "x", "g_pusat"] + [f"g_p{p}" for p in range(8)]
                   + [f"bit_p{p}" for p in range(8)] + ["U", "jumlah_bit_1", "kategori"])
    df_rinci = pd.DataFrame(rincian, columns=kolom_rinci)
    cacah = np.bincount(df_rinci["kategori"].values, minlength=10)

    return {"rgb": rgb, "hsv": hsv, "gray": gray, "momen": momen,
            "rincian_lbp": df_rinci, "cacah_lbp": cacah, "hist_lbp": cacah / cacah.sum()}


# =====================================================================
# 7. PENULISAN EXCEL
# =====================================================================
WARNA_HEADER = PatternFill("solid", fgColor="2E7D32")
WARNA_JUDUL  = PatternFill("solid", fgColor="C8E6C9")


def _nilai(v):
    """Ubah tipe numpy ke tipe Python biasa agar bisa ditulis ke Excel."""
    if isinstance(v, (np.floating, float)):
        return round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def tulis_tabel(ws, df, baris=1, kolom=1):
    """Tulis DataFrame ke worksheet. Mengembalikan nomor baris kosong berikutnya."""
    for j, nama in enumerate(df.columns):
        sel = ws.cell(baris, kolom + j, str(nama))
        sel.font = Font(bold=True, color="FFFFFF")
        sel.fill = WARNA_HEADER
        sel.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, baris_data in enumerate(df.itertuples(index=False)):
        for j, v in enumerate(baris_data):
            ws.cell(baris + 1 + i, kolom + j, _nilai(v))
    return baris + len(df) + 2


def tulis_judul(ws, teks, baris, kolom=1):
    sel = ws.cell(baris, kolom, teks)
    sel.font = Font(bold=True, size=12)
    sel.fill = WARNA_JUDUL
    return baris + 1


def tulis_matriks(ws, matriks, baris, kolom, label_baris, label_kolom, judul=None):
    """Tulis matriks kecil dengan label baris (y) dan kolom (x). Mengembalikan baris kosong berikutnya."""
    if judul:
        ws.cell(baris, kolom, judul).font = Font(bold=True)
        baris += 1
    for j, lk in enumerate(label_kolom):
        sel = ws.cell(baris, kolom + 1 + j, lk)
        sel.font = Font(bold=True, color="FFFFFF"); sel.fill = WARNA_HEADER
        sel.alignment = Alignment(horizontal="center")
    for i, lb in enumerate(label_baris):
        sel = ws.cell(baris + 1 + i, kolom, lb)
        sel.font = Font(bold=True, color="FFFFFF"); sel.fill = WARNA_HEADER
        for j in range(len(label_kolom)):
            ws.cell(baris + 1 + i, kolom + 1 + j, _nilai(matriks[i][j]))
    return baris + len(label_baris) + 2


def atur_lebar_kolom(ws, maks=42):
    for kolom in ws.columns:
        panjang = max((len(str(c.value)) for c in kolom if c.value is not None), default=8)
        ws.column_dimensions[get_column_letter(kolom[0].column)].width = min(max(panjang + 2, 8), maks)


def tulis_excel(ctx):
    """Menulis seluruh hasil ke FILE_EXCEL. ctx = kamus berisi semua hasil perhitungan."""
    wb = Workbook()

    # ---- Sheet 1: Ringkasan ----
    ws = wb.active
    ws.title = "Ringkasan"
    m = ctx["metrik"]
    baris_ringkasan = [
        ("Judul", "Klasifikasi Kesegaran Cabai Rawit Hijau dengan K-Nearest Neighbor"),
        ("Jumlah foto total", len(ctx["df"])),
        ("Jumlah foto per kelas", ", ".join(f"{k}: {n}" for k, n in ctx["df"]["Label"].value_counts().items())),
        ("Ukuran gambar (resize)", f"{UKURAN_GAMBAR[0]} x {UKURAN_GAMBAR[1]} piksel"),
        ("Jumlah fitur", len(NAMA_FITUR)),
        ("Fitur warna (HSV)", "H_mean, H_std, S_mean, S_std, V_mean, V_std"),
        ("Fitur tekstur (LBP uniform P=8 R=1)", "Histogram 10 kategori (LBP_kat0 s.d. LBP_kat9_tidak_seragam)"),
        ("Normalisasi", "Min-max, min dan max dari data latih"),
        ("Pembagian data", f"{int(round((1 - PORSI_UJI) * 100))}:{int(round(PORSI_UJI * 100))} per kelas (seed={SEED})"),
        ("Jumlah data latih / uji", f"{ctx['n_latih']} / {ctx['n_uji']}"),
        ("Nilai K", K),
        ("Jarak", "Euclidean"),
        ("Kelas positif (untuk presisi/recall)", "segar"),
        ("TP / FN / FP / TN", f"{m['TP']} / {m['FN']} / {m['FP']} / {m['TN']}"),
        ("Akurasi (data uji)", round(m["akurasi"], 4)),
        ("Presisi (data uji)", round(m["presisi"], 4)),
        ("Recall (data uji)", round(m["recall"], 4)),
        ("F1-score (data uji)", round(m["f1"], 4)),
        ("Foto sampel (untuk Excel manual)", ctx["nama_sampel"]),
    ]
    for i, (k_, v_) in enumerate(baris_ringkasan, start=1):
        ws.cell(i, 1, k_).font = Font(bold=True)
        ws.cell(i, 2, _nilai(v_))
    atur_lebar_kolom(ws, maks=80)

    # ---- Sheet 2: Fitur mentah ----
    ws = wb.create_sheet("Fitur_Mentah")
    tulis_tabel(ws, ctx["df"][["Nama_File", "Label", "Peran"] + NAMA_FITUR])
    ws.freeze_panes = "D2"; atur_lebar_kolom(ws)

    # ---- Sheet 3: Pembagian data ----
    ws = wb.create_sheet("Pembagian_Data")
    tulis_tabel(ws, ctx["df"][["Nama_File", "Label", "Peran"]].sort_values(["Peran", "Label", "Nama_File"]))
    ws.freeze_panes = "A2"; atur_lebar_kolom(ws)

    # ---- Sheet 4: Min-Max data latih ----
    ws = wb.create_sheet("Min_Max_Latih")
    tulis_tabel(ws, pd.DataFrame({"Fitur": NAMA_FITUR, "Min_latih": ctx["x_min"], "Max_latih": ctx["x_max"],
                                  "Rentang": ctx["x_max"] - ctx["x_min"]}))
    atur_lebar_kolom(ws)

    # ---- Sheet 5: Fitur ternormalisasi ----
    ws = wb.create_sheet("Fitur_Ternormalisasi")
    tulis_tabel(ws, ctx["df_norm"])
    ws.freeze_panes = "D2"; atur_lebar_kolom(ws)

    # ---- Sheet 6: Hasil klasifikasi (JAWABAN FINAL) ----
    ws = wb.create_sheet("Hasil_Klasifikasi")
    tulis_tabel(ws, ctx["df_hasil"])
    ws.freeze_panes = "A2"; atur_lebar_kolom(ws)

    # ---- Sheet 7: Matriks konfusi ----
    ws = wb.create_sheet("Matriks_Konfusi")
    tulis_matriks(ws, [[m["TP"], m["FN"]], [m["FP"], m["TN"]]], 1, 1,
                  ["Asli: segar", "Asli: tidak_segar"], ["Prediksi: segar", "Prediksi: tidak_segar"],
                  judul="Matriks konfusi data uji (positif = segar)")
    r = 6
    for nama, nilai, rumus in [("Akurasi", m["akurasi"], "(TP+TN) / jumlah data uji"),
                               ("Presisi", m["presisi"], "TP / (TP+FP)"),
                               ("Recall", m["recall"], "TP / (TP+FN)"),
                               ("F1-score", m["f1"], "2 x presisi x recall / (presisi + recall)")]:
        ws.cell(r, 1, nama).font = Font(bold=True); ws.cell(r, 2, round(nilai, 4)); ws.cell(r, 3, rumus); r += 1
    atur_lebar_kolom(ws)

    # ---- Sheet 8: Jejak sampel ----
    ws = wb.create_sheet("Jejak_Sampel")
    tulis_jejak_sampel(ws, ctx)

    # ---- Sheet 9: Detail KNN sampel ----
    ws = wb.create_sheet("Detail_KNN_Sampel")
    r = tulis_judul(ws, f"Foto sampel: {ctx['nama_sampel']} | kelas asli: {ctx['label_sampel']} | K = {K}", 1)
    r += 1
    r = tulis_judul(ws, "Vektor fitur sampel: mentah dan ternormalisasi", r)
    r = tulis_tabel(ws, pd.DataFrame({"Fitur": NAMA_FITUR, "Nilai_mentah": ctx["fitur_sampel"],
                                      "Min_latih": ctx["x_min"], "Max_latih": ctx["x_max"],
                                      "Nilai_ternormalisasi": ctx["fitur_sampel_norm"]}), baris=r)
    r = tulis_judul(ws, "Jarak Euclidean sampel ke seluruh data latih (terurut dari yang terdekat)", r)
    r = tulis_tabel(ws, ctx["df_jarak"], baris=r)
    ringkas = ctx["df_jarak"].head(K)
    r = tulis_judul(ws, f"Voting {K} tetangga terdekat", r)
    ws.cell(r, 1, "Jumlah tetangga segar"); ws.cell(r, 2, int((ringkas["Kelas"] == "segar").sum())); r += 1
    ws.cell(r, 1, "Jumlah tetangga tidak_segar"); ws.cell(r, 2, int((ringkas["Kelas"] == "tidak_segar").sum())); r += 1
    ws.cell(r, 1, "Prediksi").font = Font(bold=True); ws.cell(r, 2, ctx["prediksi_sampel"]).font = Font(bold=True); r += 1
    ws.cell(r, 1, "Kelas asli"); ws.cell(r, 2, ctx["label_sampel"])
    atur_lebar_kolom(ws)

    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    wb.save(FILE_EXCEL)


def tulis_jejak_sampel(ws, ctx):
    """Sheet berisi nilai asli patch 5x5 dan nilai antara untuk dihitung ulang manual."""
    jp = ctx["jejak"]
    r0, c0, n = PATCH_BARIS, PATCH_KOLOM, UKURAN_PATCH
    lb = [f"y={r0 + i}" for i in range(n)]
    lk = [f"x={c0 + j}" for j in range(n)]

    r = tulis_judul(ws, "A. Informasi foto sampel", 1)
    info = [("Nama file", ctx["nama_sampel"]), ("Kelas asli", ctx["label_sampel"]),
            ("Ukuran foto asli (tinggi x lebar)", ctx["ukuran_asli_sampel"]),
            ("Ukuran setelah resize (lebar x tinggi)", f"{UKURAN_GAMBAR[0]} x {UKURAN_GAMBAR[1]}"),
            ("Lokasi patch (indeks dari 0)", f"baris {r0}..{r0 + n - 1}, kolom {c0}..{c0 + n - 1} ({n}x{n} = {n * n} piksel)"),
            ("Catatan", "Semua nilai patch diambil dari gambar SETELAH resize 128x128 (urutan kanal RGB).")]
    for k_, v_ in info:
        ws.cell(r, 1, k_).font = Font(bold=True); ws.cell(r, 2, v_); r += 1
    r += 1

    r = tulis_judul(ws, "B. Nilai piksel patch (RGB, 0-255)", r)
    for idx, nama in enumerate(["R (merah)", "G (hijau)", "B (biru)"]):
        r = tulis_matriks(ws, jp["rgb"][:, :, idx], r, 1, lb, lk, judul=f"Kanal {nama}")

    r = tulis_judul(ws, "C. Hasil konversi RGB -> HSV pada patch (skala OpenCV: H 0-179, S 0-255, V 0-255)", r)
    for idx, nama in enumerate(["H (hue)", "S (saturation)", "V (value)"]):
        r = tulis_matriks(ws, jp["hsv"][:, :, idx], r, 1, lb, lk, judul=f"Kanal {nama}")

    r = tulis_judul(ws, "D. Mean dan std (populasi) patch, 25 piksel", r)
    nm = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std"]
    r = tulis_tabel(ws, pd.DataFrame({"Fitur": nm, "Nilai_patch": jp["momen"]}), baris=r)

    r = tulis_judul(ws, "E. Grayscale patch (0-255), dasar perhitungan LBP", r)
    r = tulis_matriks(ws, jp["gray"], r, 1, lb, lk)

    r = tulis_judul(ws, "F. LBP uniform: 9 piksel dalam patch (tetangga: p0=kanan, p1=kanan-atas, p2=atas, p3=kiri-atas, "
                        "p4=kiri, p5=kiri-bawah, p6=bawah, p7=kanan-bawah)", r)
    r = tulis_tabel(ws, jp["rincian_lbp"], baris=r)

    r = tulis_judul(ws, "G. Mini-histogram LBP dari 9 piksel patch (bin = kategori)", r)
    r = tulis_tabel(ws, pd.DataFrame({"Kategori": NAMA_LBP, "Jumlah_piksel": jp["cacah_lbp"],
                                      "Proporsi (jumlah/9)": jp["hist_lbp"]}), baris=r)

    r = tulis_judul(ws, "H. Fitur SELURUH foto (dihitung kode dari semua piksel; inilah nilai yang masuk KNN)", r)
    r = tulis_tabel(ws, pd.DataFrame({"Fitur": NAMA_FITUR, "Nilai_mentah": ctx["fitur_sampel"],
                                      "Nilai_ternormalisasi": ctx["fitur_sampel_norm"]}), baris=r)
    ws.cell(r, 1, ("Catatan: histogram LBP seluruh foto dihitung dari 126 x 126 = 15.876 piksel (tepi 1 piksel dilewati), "
                   "mean/std HSV dari 128 x 128 = 16.384 piksel."))
    atur_lebar_kolom(ws, maks=30)


# =====================================================================
# 8. GAMBAR UNTUK LAPORAN
# =====================================================================
def simpan_gambar(ctx):
    FOLDER_GAMBAR.mkdir(parents=True, exist_ok=True)
    img = ctx["img_sampel"]
    r0, c0, n = PATCH_BARIS, PATCH_KOLOM, UKURAN_PATCH

    # 1) sampel + posisi patch + zoom patch
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(img); ax[0].set_title(f"{ctx['nama_sampel']} (resize 128x128)")
    ax[0].add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, edgecolor="red", linewidth=1.5))
    ax[1].imshow(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cmap="gray"); ax[1].set_title("Grayscale")
    ax[1].add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, edgecolor="red", linewidth=1.5))
    ax[2].imshow(ctx["jejak"]["rgb"], interpolation="nearest"); ax[2].set_title(f"Patch {n}x{n} (diperbesar)")
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.savefig(FOLDER_GAMBAR / "1_sampel_dan_patch.png", dpi=150); plt.close()

    # 2) histogram LBP foto sampel
    plt.figure(figsize=(8, 3.6))
    plt.bar(range(10), ctx["fitur_sampel"][6:], color="#2e7d32")
    plt.xticks(range(10), [f"kat{i}" for i in range(9)] + ["kat9\n(tdk seragam)"], fontsize=8)
    plt.ylabel("Proporsi piksel"); plt.title(f"Histogram LBP uniform: {ctx['nama_sampel']}")
    plt.tight_layout(); plt.savefig(FOLDER_GAMBAR / "2_histogram_lbp_sampel.png", dpi=150); plt.close()

    # 3) rata-rata histogram LBP per kelas
    df = ctx["df"]
    lebar, x = 0.38, np.arange(10)
    plt.figure(figsize=(8.5, 3.8))
    for j, kelas in enumerate(KELAS):
        plt.bar(x + (j - 0.5) * lebar, df[df["Label"] == kelas][NAMA_LBP].mean().values, width=lebar, label=kelas)
    plt.xticks(x, [f"kat{i}" for i in range(9)] + ["kat9"], fontsize=8)
    plt.ylabel("Rata-rata proporsi"); plt.title("Rata-rata histogram LBP per kelas (seluruh data)")
    plt.legend(); plt.tight_layout(); plt.savefig(FOLDER_GAMBAR / "3_histogram_lbp_rata_kelas.png", dpi=150); plt.close()

    # 4) matriks konfusi
    m = ctx["metrik"]
    mat = np.array([[m["TP"], m["FN"]], [m["FP"], m["TN"]]])
    plt.figure(figsize=(4.2, 3.8))
    plt.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, mat[i, j], ha="center", va="center", fontsize=16)
    plt.xticks([0, 1], ["segar", "tidak_segar"]); plt.yticks([0, 1], ["segar", "tidak_segar"])
    plt.xlabel("Prediksi"); plt.ylabel("Kelas asli"); plt.title(f"Matriks konfusi (K={K})")
    plt.tight_layout(); plt.savefig(FOLDER_GAMBAR / "4_matriks_konfusi.png", dpi=150); plt.close()


# =====================================================================
# PROGRAM UTAMA
# =====================================================================
def main():
    # ---------- 1-2. Baca foto dan ekstraksi fitur ----------
    daftar = []
    for kelas in KELAS:
        folder = FOLDER_DATASET / kelas
        if not folder.is_dir():
            raise SystemExit(f"Folder tidak ditemukan: {folder}\nPastikan struktur: dataset_cabai/segar dan dataset_cabai/tidak_segar")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                daftar.append((p, kelas))
    if not daftar:
        raise SystemExit("Tidak ada foto di dataset_cabai.")
    print(f"Foto ditemukan: {len(daftar)}")

    nama, label, fitur, gambar = [], [], [], {}
    for p, kelas in daftar:
        img = baca_dan_resize(p)
        if img is None:
            print("  Gagal membaca (dilewati):", p)
            continue
        nama.append(p.name); label.append(kelas)
        fitur.append(ekstraksi_fitur(img))
        gambar[(kelas, p.name)] = (p, img)
    label = np.array(label)
    X_mentah = np.array(fitur)
    print(f"Ekstraksi selesai: {X_mentah.shape[0]} foto x {X_mentah.shape[1]} fitur")

    # ---------- 3. Pembagian data ----------
    peran = bagi_data(label)
    idx_latih = np.where(peran == "latih")[0]
    idx_uji = np.where(peran == "uji")[0]
    print(f"Data latih: {len(idx_latih)} | Data uji: {len(idx_uji)}")

    df = pd.DataFrame(X_mentah, columns=NAMA_FITUR)
    df.insert(0, "Nama_File", nama); df.insert(1, "Label", label); df.insert(2, "Peran", peran)

    # ---------- 4. Normalisasi (min-max dari data latih) ----------
    x_min, x_max, _ = hitung_minmax(X_mentah[idx_latih])
    X_norm = normalisasi(X_mentah, x_min, x_max)
    X_latih, y_latih = X_norm[idx_latih], label[idx_latih]
    nama_latih = np.array(nama)[idx_latih]

    df_norm = pd.DataFrame(X_norm, columns=NAMA_FITUR)
    df_norm.insert(0, "Nama_File", nama); df_norm.insert(1, "Label", label); df_norm.insert(2, "Peran", peran)

    # ---------- 5-6. KNN dan evaluasi data uji ----------
    baris_hasil, prediksi_uji = [], []
    for i in idx_uji:
        pred, urutan, jarak = prediksi_knn(X_norm[i], X_latih, y_latih, K)
        prediksi_uji.append(pred)
        baris = {"No": len(baris_hasil) + 1, "Nama_File": nama[i], "Kelas_Asli": label[i],
                 "Prediksi": pred, "Hasil": "Benar" if pred == label[i] else "Salah"}
        for t, u in enumerate(urutan, start=1):
            baris[f"Tetangga_{t}"] = nama_latih[u]
            baris[f"Kelas_{t}"] = y_latih[u]
            baris[f"Jarak_{t}"] = jarak[u]
        baris_hasil.append(baris)
    df_hasil = pd.DataFrame(baris_hasil)
    y_uji, prediksi_uji = label[idx_uji], np.array(prediksi_uji)

    TP = int(np.sum((y_uji == "segar") & (prediksi_uji == "segar")))
    TN = int(np.sum((y_uji == "tidak_segar") & (prediksi_uji == "tidak_segar")))
    FP = int(np.sum((y_uji == "tidak_segar") & (prediksi_uji == "segar")))
    FN = int(np.sum((y_uji == "segar") & (prediksi_uji == "tidak_segar")))
    akurasi = (TP + TN) / len(y_uji)
    presisi = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * presisi * recall / (presisi + recall) if (presisi + recall) else 0.0
    metrik = dict(TP=TP, TN=TN, FP=FP, FN=FN, akurasi=akurasi, presisi=presisi, recall=recall, f1=f1)

    # ---------- Foto sampel untuk Excel manual ----------
    nama_uji = [nama[i] for i in idx_uji]
    nama_sampel = FOTO_SAMPEL if FOTO_SAMPEL else nama_uji[0]
    if nama_sampel not in nama_uji:
        raise SystemExit(f"FOTO_SAMPEL '{nama_sampel}' bukan data uji.\nData uji yang tersedia: {nama_uji}")
    i_sampel = idx_uji[nama_uji.index(nama_sampel)]
    label_sampel = label[i_sampel]
    path_sampel, img_sampel = gambar[(label_sampel, nama_sampel)]
    pred_sampel, _, jarak_sampel = prediksi_knn(X_norm[i_sampel], X_latih, y_latih, K)
    df_jarak = pd.DataFrame({"Nama_File_Latih": nama_latih, "Kelas": y_latih, "Jarak_Euclidean": jarak_sampel}
                            ).sort_values("Jarak_Euclidean", kind="stable").reset_index(drop=True)
    df_jarak.insert(0, "Peringkat", np.arange(1, len(df_jarak) + 1))
    tinggi_asli, lebar_asli = cv2.imread(str(path_sampel)).shape[:2]

    ctx = dict(df=df, df_norm=df_norm, df_hasil=df_hasil, metrik=metrik, x_min=x_min, x_max=x_max,
               n_latih=len(idx_latih), n_uji=len(idx_uji), nama_sampel=nama_sampel, label_sampel=label_sampel,
               ukuran_asli_sampel=f"{tinggi_asli} x {lebar_asli}", img_sampel=img_sampel,
               fitur_sampel=X_mentah[i_sampel], fitur_sampel_norm=X_norm[i_sampel],
               prediksi_sampel=pred_sampel, df_jarak=df_jarak, jejak=jejak_patch(img_sampel))

    # ---------- 7. Simpan ----------
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        tulis_excel(ctx)
    except PermissionError:
        raise SystemExit(f"Tidak bisa menulis {FILE_EXCEL}. Tutup file Excel itu dulu jika sedang terbuka, lalu jalankan ulang.")
    simpan_gambar(ctx)
    np.savez(FILE_MODEL, X_latih=X_latih, y_latih=y_latih, nama_latih=nama_latih,
             x_min=x_min, x_max=x_max, k=np.array(K), nama_fitur=np.array(NAMA_FITUR))

    # ---------- Ringkasan di terminal ----------
    print("\n===== HASIL (DATA UJI) =====")
    print(df_hasil[["Nama_File", "Kelas_Asli", "Prediksi", "Hasil"]].to_string(index=False))
    print(f"\nK = {K} | TP={TP} FN={FN} FP={FP} TN={TN}")
    print(f"Akurasi {akurasi:.4f} | Presisi {presisi:.4f} | Recall {recall:.4f} | F1 {f1:.4f}")
    print(f"\nFoto sampel untuk Excel manual: {nama_sampel} (kelas asli {label_sampel}, prediksi {pred_sampel})")
    print(f"Excel     : {FILE_EXCEL}")
    print(f"Gambar    : {FOLDER_GAMBAR}")
    print(f"Model     : {FILE_MODEL}")


if __name__ == "__main__":
    main()
