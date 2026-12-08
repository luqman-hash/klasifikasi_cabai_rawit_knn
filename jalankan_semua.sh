#!/usr/bin/env bash
# Menjalankan klasifikasi_cabai.py dan menyimpan seluruh keluaran terminal
# beserta versi Python/paket ke output/log_eksekusi.txt (bukti eksekusi untuk laporan).
# Path lengkap komputer diganti "./" agar nama folder pribadi tidak ikut terunggah.
#
# Cara pakai (dari folder proyek, venv sudah aktif):
#     bash jalankan_semua.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d dataset_cabai/segar ] || [ ! -d dataset_cabai/tidak_segar ]; then
    echo "Folder dataset_cabai/segar dan dataset_cabai/tidak_segar tidak ditemukan." >&2
    exit 1
fi

mkdir -p output
{
    echo "=== LOG EKSEKUSI klasifikasi_cabai.py ==="
    echo "Waktu     : $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "Python    : $(python --version 2>&1)"
    echo "Paket     :"
    python -m pip freeze 2>/dev/null | grep -i -E '^(opencv-python|numpy|pandas|matplotlib|openpyxl)==' | sed 's/^/  /' || true
    echo "Jumlah foto segar       : $(ls dataset_cabai/segar | wc -l)"
    echo "Jumlah foto tidak_segar : $(ls dataset_cabai/tidak_segar | wc -l)"
    echo "-----------------------------------------"
    python klasifikasi_cabai.py
    echo "-----------------------------------------"
    echo "Selesai: $(date '+%Y-%m-%d %H:%M:%S %Z')"
} 2>&1 | sed "s#$PWD/#./#g" | tee output/log_eksekusi.txt
