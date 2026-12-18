"""
Ekstraksi ringkasan laporan agregat TBC.07 (Blok 2) Kabupaten Bintan.

Membaca file seperti:
  Kab_Bintan_TERDUGA_Januari-Desember_2025.xlsx
  Kab_Bintan_TERDUGA_Januari-Agustus_2026.xlsx

Register individual (Januari-Desember per tahun, tanpa pola TERDUGA_/TBC.07)
tidak ikut dibaca. Hasil disimpan ke:
  Output/Validasi_Eksternal_TBC07.csv
sebagai bahan perbandingan eksternal Bab IV (terduga dan terdiagnosis, L/P/Total).
"""

import glob
import os
import re

import pandas as pd
from openpyxl import load_workbook

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "Output")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "Validasi_Eksternal_TBC07.csv")

KOLOM = [
    "Sumber_File",
    "Wilayah",
    "Periode",
    "Tahun",
    "Kode_Indikator",
    "Indikator",
    "L",
    "P",
    "Total",
]


def _adalah_laporan_agregat(nama_file: str) -> bool:
    """Sama dengan saringan di preprocess: TBC.07 / TBC07 / TERDUGA_ / TERDUGA-."""
    nama = os.path.basename(nama_file).upper()
    if nama.startswith("~$"):
        return False
    if "TBC.07" in nama or "TBC07" in nama:
        return True
    return re.search(r"TERDUGA[_\-]", nama) is not None


def _cari_file_tbc07(folder: str) -> list:
    paths = []
    for pola in ("*.xlsx", "*.xls"):
        paths.extend(glob.glob(os.path.join(folder, pola)))
    return sorted(p for p in paths if _adalah_laporan_agregat(p))


def _teks(nilai) -> str:
    if nilai is None:
        return ""
    return re.sub(r"\s+", " ", str(nilai)).strip()


def _angka(nilai):
    if nilai is None or isinstance(nilai, bool):
        return None
    if isinstance(nilai, (int, float)):
        return int(nilai) if float(nilai).is_integer() else float(nilai)
    teks = str(nilai).strip().replace(" ", "")
    if not teks or teks in {"-", "-"}:
        return None
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", teks):
        teks = teks.replace(".", "")
    elif "," in teks and "." not in teks:
        teks = teks.replace(",", ".")
    try:
        angka = float(teks)
    except ValueError:
        return None
    return int(angka) if angka.is_integer() else angka


def _ekstrak_satu(path: str) -> list:
    wb = load_workbook(path, data_only=True, read_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        baris = []
        for row in ws.iter_rows(values_only=True):
            baris.append(list(row))
    finally:
        wb.close()

    periode = ""
    wilayah = ""
    for row in baris:
        for sel in row:
            teks = _teks(sel)
            cocok = re.search(r"Periode\s*:\s*(.+)", teks, flags=re.IGNORECASE)
            if cocok:
                periode = cocok.group(1).strip()
            if re.fullmatch(r"Kab\.?\s+\S.*", teks, flags=re.IGNORECASE) and not wilayah:
                wilayah = teks

    indeks_header = None
    kol_l = kol_p = kol_t = None
    for i, row in enumerate(baris):
        posisi = {}
        for j, sel in enumerate(row):
            kunci = _teks(sel).lower()
            if kunci in {"l", "p", "total"}:
                posisi[kunci] = j
        if {"l", "p", "total"} <= posisi.keys():
            indeks_header = i
            kol_l, kol_p, kol_t = posisi["l"], posisi["p"], posisi["total"]
            if not wilayah:
                for sel in row:
                    teks = _teks(sel)
                    if teks and teks.lower() not in {"l", "p", "total"}:
                        wilayah = teks
                        break
            break

    if indeks_header is None:
        raise ValueError(f"Header L/P/Total tidak ditemukan: {os.path.basename(path)}")

    tahun = None
    cocok_tahun = re.search(r"(202\d)", periode) or re.search(r"(202\d)", os.path.basename(path))
    if cocok_tahun:
        tahun = int(cocok_tahun.group(1))

    hasil = []
    for row in baris[indeks_header + 1:]:
        label = ""
        for sel in row:
            teks = _teks(sel)
            if len(teks) >= 8:
                label = teks
                break
        if not label:
            continue

        rendah = label.lower()
        seluruh_terduga = "jumlah seluruh terduga" in rendah
        terdiagnosis = "terdiagnosis" in rendah and "memulai pengobatan" not in rendah
        if not (seluruh_terduga or terdiagnosis):
            continue

        def ambil(indeks):
            if indeks is None or indeks >= len(row):
                return None
            return _angka(row[indeks])

        nilai_l = ambil(kol_l)
        nilai_p = ambil(kol_p)
        nilai_t = ambil(kol_t)
        if nilai_t is None and nilai_l is not None and nilai_p is not None:
            nilai_t = nilai_l + nilai_p

        kode = ""
        cocok_kode = re.match(r"(\d+)\s*[\.\)]", label)
        if cocok_kode:
            kode = cocok_kode.group(1)

        hasil.append({
            "Sumber_File": os.path.basename(path),
            "Wilayah": wilayah,
            "Periode": periode,
            "Tahun": tahun,
            "Kode_Indikator": kode,
            "Indikator": re.sub(r"^\d+\s*[\.\)]\s*", "", label),
            "L": nilai_l,
            "P": nilai_p,
            "Total": nilai_t,
        })

    if not hasil:
        raise ValueError(f"Indikator terduga/terdiagnosis tidak ditemukan: {os.path.basename(path)}")
    return hasil


def main():
    files = _cari_file_tbc07(BASE_DIR)
    if not files:
        raise FileNotFoundError(
            "Tidak ada laporan agregat TBC.07 / TERDUGA_* di folder project."
        )

    print("=" * 68)
    print("  EKSTRAKSI VALIDASI EKSTERNAL TBC.07")
    print("=" * 68)
    print(f"  Folder sumber : {BASE_DIR}")
    print(f"  File agregat  : {len(files)}")

    semua = []
    for path in files:
        print(f"  * {os.path.basename(path)}")
        semua.extend(_ekstrak_satu(path))

    df = pd.DataFrame(semua, columns=KOLOM)
    df = df.sort_values(["Tahun", "Sumber_File", "Kode_Indikator"], kind="stable").reset_index(drop=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("-" * 68)
    print(df.to_string(index=False))
    print("-" * 68)
    print(f"  Tersimpan: {OUTPUT_CSV}  ({len(df)} baris)")
    print("=" * 68)
    return df


if __name__ == "__main__":
    main()
