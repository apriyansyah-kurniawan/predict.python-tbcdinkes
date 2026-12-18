import os
import re
import glob
import warnings
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from typing import Optional

try:
    import tkinter as tk
    from tkinter import filedialog
    HAS_TKINTER = True
except ImportError:
    HAS_TKINTER = False

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# config
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR   = BASE_DIR
OUTPUT_FILE = os.path.join(BASE_DIR, "Final_Dataset_TB_Bintan_Weekly.xlsx")
SHEET_NAME  = "Data_Mingguan_TB"

# kepadatan penduduk Kab. Bintan per tahun (jiwa/km²) - sumber: BPS Kab. Bintan Dalam Angka
POPULATION_DENSITY_BY_YEAR = {
    2020: 121.01,
    2021: 123.32,
    2022: 125.76,
    2023: 125.84,
    2024: 129.31,
    2025: 138.34,
    2026: 138.34,
}


# ─────────────────────────────────────────────────────────────────────────────
# fungsi pemilihan file (dialog gui + fallback auto-scan)
# ─────────────────────────────────────────────────────────────────────────────

def _mode_pipeline_otomatis() -> bool:
    return os.environ.get("TB_PIPELINE_AUTO", "").strip().lower() in {"1", "true", "yes", "y"}


def _adalah_laporan_agregat(nama_file: str) -> bool:
    """
    Laporan rekap TBC.07 (bukan register individual).
    Contoh: Kab_Bintan_TERDUGA_Januari-Desember_2025.xlsx,
    Kab_Bintan_TERDUGA_Januari-Agustus_2026.xlsx, atau nama yang memuat TBC.07.
    """
    nama = nama_file.upper()
    if "TBC.07" in nama or "TBC07" in nama:
        return True
    return re.search(r"TERDUGA[_\-]", nama) is not None


def pilih_file_register_tb(default_dir: str) -> list:
    """
    Membuka jendela dialog untuk memilih satu atau banyak file Excel register TB.
    Jika dialog dibatalkan, GUI tidak tersedia, atau skrip dijalankan dari
    run_pipeline (TB_PIPELINE_AUTO=1), otomatis memindai folder project.
    File laporan agregat TBC.07 / TERDUGA_* diabaikan agar tidak masuk pemrosesan.
    """
    selected_paths = []
    if HAS_TKINTER and not _mode_pipeline_otomatis():
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            paths = filedialog.askopenfilenames(
                initialdir=default_dir,
                title="Pilih File Register TB Kabupaten Bintan (Bisa Pilih Banyak File)",
                filetypes=[("Excel Files", "*.xlsx *.xls"), ("All Files", "*.*")],
            )
            root.destroy()
            selected_paths = list(paths)
        except Exception as e:
            print(f"  ⚠ Dialog GUI tidak dapat dibuka ({e}), beralih ke pemindaian folder...")

    if not selected_paths:
        print("  ℹ Tidak ada file dipilih lewat dialog. Memindai otomatis folder project...")
        for pola in ["*.xlsx", "*.xls"]:
            selected_paths.extend(glob.glob(os.path.join(default_dir, pola)))

    daftar_terdeteksi = {}
    for path in sorted(selected_paths):
        nama_file = os.path.basename(path)
        if nama_file.startswith("~$") or "Final_Dataset_TB" in nama_file:
            continue
        if _adalah_laporan_agregat(nama_file):
            print(f"  ⚠ Melewati laporan agregat (bukan register individual): {nama_file}")
            continue

        match_tahun = re.search(r"(202\d)", nama_file)
        if not match_tahun:
            print(f"  ⚠ Melewati file tanpa keterangan tahun di nama file: {nama_file}")
            continue

        tahun = int(match_tahun.group(1))
        # Prioritaskan .xlsx jika ada versi .xls dan .xlsx untuk tahun yang sama
        if tahun not in daftar_terdeteksi or nama_file.lower().endswith(".xlsx"):
            daftar_terdeteksi[tahun] = path

    return [(daftar_terdeteksi[thn], thn) for thn in sorted(daftar_terdeteksi.keys())]


# ─────────────────────────────────────────────────────────────────────────────
# fungsi utilitas
# ─────────────────────────────────────────────────────────────────────────────

def temukan_baris_header(raw_df: pd.DataFrame) -> int:
    kata_kunci = ["no. urut", "no urut", "nama lengkap", "tanggal didaftar"]
    for i, row in raw_df.iterrows():
        baris_str = " ".join(str(v).lower() for v in row.tolist())
        if any(k in baris_str for k in kata_kunci):
            return i
    raise ValueError("Baris header tidak ditemukan dalam file.")


def deteksi_format_file(raw_df: pd.DataFrame, baris_header: int) -> str:
    teks_header = " ".join(str(v).lower() for v in raw_df.iloc[:baris_header].values.flatten())
    if "register laboratorium" in teks_header:
        return "laboratorium"
    return "terduga"


def cari_kolom_berdasarkan_kata_kunci(df: pd.DataFrame, kata_kunci_list: list) -> Optional[str]:
    for col in df.columns:
        col_lower = str(col).lower()
        for kk in kata_kunci_list:
            if kk.lower() in col_lower:
                return col
    return None


def encode_biner(series: pd.Series, nilai_positif: list, nilai_negatif: list) -> pd.Series:
    nilai_positif_lower = [str(v).lower() for v in nilai_positif]
    nilai_negatif_lower = [str(v).lower() for v in nilai_negatif]

    def _encode(val):
        if pd.isna(val):
            return 0
        val_lower = str(val).strip().lower()
        if any(pos in val_lower for pos in nilai_positif_lower):
            return 1
        if any(neg in val_lower for neg in nilai_negatif_lower):
            return 0
        return 0

    return series.apply(_encode)


# ─────────────────────────────────────────────────────────────────────────────
# fungsi muat dan bersihkan per file
# ─────────────────────────────────────────────────────────────────────────────

def proses_format_laboratorium(raw_df: pd.DataFrame, baris_header: int, tahun: int) -> pd.DataFrame:
    print(f"  [{tahun}] Format: Register Laboratorium → pemrosesan khusus...")
    baris_data_mulai = baris_header + 5
    data_raw = raw_df.iloc[baris_data_mulai:].copy().reset_index(drop=True)

    col_nama = data_raw.columns[5]
    col_nik  = data_raw.columns[6]
    col_tgl  = data_raw.columns[14]

    df = pd.DataFrame({
        "Tanggal"   : data_raw[col_tgl],
        "Pasien_ID" : data_raw[col_nik].fillna(data_raw[col_nama]),
        "Status_HIV": 0,
        "Status_DM" : 0,
    })

    df = df.dropna(subset=["Pasien_ID"])
    df = df[~df["Pasien_ID"].astype(str).str.strip().isin(["nan", "", "NIK", "Nama"])]
    return df


def proses_format_terduga(raw_df: pd.DataFrame, baris_header: int, tahun: int) -> pd.DataFrame:
    print(f"  [{tahun}] Format: Register Terduga TBC → pemrosesan standar...")
    baris_data_mulai = baris_header + 4
    data_raw = raw_df.iloc[baris_data_mulai:].copy()
    data_raw.columns = raw_df.iloc[baris_header].tolist()
    data_raw = data_raw.reset_index(drop=True)

    col_tgl = cari_kolom_berdasarkan_kata_kunci(data_raw, ["tanggal didaftar", "tanggal", "tgl"])
    col_nik = cari_kolom_berdasarkan_kata_kunci(data_raw, ["nik", "nomor induk", "nomor identitas"])
    col_hiv = cari_kolom_berdasarkan_kata_kunci(data_raw, ["status hiv", "hiv"])
    col_dm  = cari_kolom_berdasarkan_kata_kunci(data_raw, ["diabetes", "dm", "riwayat diabet"])

    if not col_tgl:
        raise ValueError(f"[{tahun}] Kolom tanggal tidak ditemukan!")
    if not col_nik:
        raise ValueError(f"[{tahun}] Kolom NIK tidak ditemukan!")

    print(f"    Kolom Tanggal : {col_tgl}")
    print(f"    Kolom NIK     : {col_nik}")
    print(f"    Kolom HIV     : {col_hiv or 'TIDAK ADA → default 0'}")
    print(f"    Kolom DM      : {col_dm  or 'TIDAK ADA → default 0'}")

    df = pd.DataFrame({
        "Tanggal"   : data_raw[col_tgl],
        "Pasien_ID" : data_raw[col_nik],
        "Status_HIV": data_raw[col_hiv] if col_hiv else 0,
        "Status_DM" : data_raw[col_dm]  if col_dm  else 0,
    })

    mask_header_sisa = df["Pasien_ID"].astype(str).str.strip().str.match(r"^\(\d+\)$")
    df = df[~mask_header_sisa]
    df = df.dropna(subset=["Pasien_ID"])
    df = df[~df["Pasien_ID"].astype(str).str.strip().isin(["nan", ""])]
    return df


def muat_dan_bersihkan(path_file: str, tahun: int) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"  Memuat file: {os.path.basename(path_file)} (Tahun {tahun})")
    print(f"{'='*60}")

    raw_df = pd.read_excel(path_file, header=None, dtype=str)
    baris_header = temukan_baris_header(raw_df)
    format_file = deteksi_format_file(raw_df, baris_header)
    print(f"  Baris header: {baris_header} | Format: {format_file.upper()}")

    if format_file == "laboratorium":
        df = proses_format_laboratorium(raw_df, baris_header, tahun)
    else:
        df = proses_format_terduga(raw_df, baris_header, tahun)

    df["Tanggal"] = pd.to_datetime(df["Tanggal"], dayfirst=True, errors="coerce")
    baris_sebelum = len(df)
    df = df.dropna(subset=["Tanggal"])
    print(f"  Validasi tanggal : {len(df)} valid (dihapus {baris_sebelum - len(df)} invalid)")

    df = df[df["Tanggal"].dt.year == tahun].copy()

    nilai_positif_hiv = ["odhiv", "positif", "reaktif", "ya", "1"]
    nilai_negatif_hiv = ["bukan odhiv", "negatif", "tidak", "tidak diketahui", "0"]
    nilai_positif_dm  = ["ya", "positif", "1"]
    nilai_negatif_dm  = ["tidak", "negatif", "tidak diketahui", "0"]

    df["Status_HIV"] = encode_biner(df["Status_HIV"].astype(str), nilai_positif_hiv, nilai_negatif_hiv)
    df["Status_DM"]  = encode_biner(df["Status_DM"].astype(str),  nilai_positif_dm,  nilai_negatif_dm)
    df["Tahun"] = tahun

    print(f"  ✓ Total baris valid ({tahun}): {len(df)} | HIV+: {df['Status_HIV'].sum()} | DM+: {df['Status_DM'].sum()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# fungsi resampling mingguan (weekly)
# ─────────────────────────────────────────────────────────────────────────────

def resample_weekly(df_gabungan: pd.DataFrame, max_tahun_data: int) -> pd.DataFrame:
    print("\n" + "="*60)
    print("  RESAMPLING MINGGUAN (WEEKLY — W-SUN)")
    print("="*60)

    df = df_gabungan.copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df = df.dropna(subset=["Tanggal"]).set_index("Tanggal").sort_index()

    df_weekly = df.resample("W-SUN").agg(
        Total_TB_Cases=("Pasien_ID", "count"),
        Total_HIV=("Status_HIV", "sum"),
        Total_DM=("Status_DM", "sum"),
    ).fillna(0)

    df_weekly = df_weekly.reset_index().rename(columns={"Tanggal": "Week_End"})

    df_weekly["Total_TB_Cases"] = df_weekly["Total_TB_Cases"].astype(int)
    df_weekly["Total_HIV"]      = df_weekly["Total_HIV"].astype(int)
    df_weekly["Total_DM"]       = df_weekly["Total_DM"].astype(int)

    batas_akhir_tahun = f"{max_tahun_data}-12-31"
    df_weekly["Tahun"]  = np.where(df_weekly["Week_End"] > batas_akhir_tahun, max_tahun_data, df_weekly["Week_End"].dt.year)
    df_weekly["Bulan"]  = df_weekly["Week_End"].dt.month
    df_weekly["Minggu"] = df_weekly["Week_End"].dt.isocalendar().week.astype(int)

    df_weekly["Population_Density"] = df_weekly["Tahun"].map(POPULATION_DENSITY_BY_YEAR).fillna(138.34)

    print(f"  ✓ Total minggu dalam dataset : {len(df_weekly)} minggu")
    print(f"  Rentang waktu : {df_weekly['Week_End'].min().date()} s/d {df_weekly['Week_End'].max().date()}")
    print(f"  Minggu dengan 0 kasus : {(df_weekly['Total_TB_Cases'] == 0).sum()} minggu")
    print(f"\n  Statistik Deskriptif Mingguan:")
    print(df_weekly[["Total_TB_Cases", "Total_HIV", "Total_DM", "Population_Density"]].describe().round(2).to_string())

    return df_weekly


# ─────────────────────────────────────────────────────────────────────────────
# fungsi export ke excel berformat rap
# ─────────────────────────────────────────────────────────────────────────────

def export_ke_excel(df: pd.DataFrame, output_path: str):
    print(f"\n{'='*60}")
    print(f"  Mengekspor ke: {output_path}")
    print(f"{'='*60}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_excel(output_path, index=False, sheet_name=SHEET_NAME)

    wb = load_workbook(output_path)
    ws = wb[SHEET_NAME]

    BIRU_TUA   = "1F4E79"
    PUTIH      = "FFFFFF"
    BIRU_MUDA  = "D6E4F0"
    ABU_TERANG = "F5F5F5"

    font_header  = Font(name="Arial", bold=True, color=PUTIH, size=11)
    fill_header  = PatternFill("solid", start_color=BIRU_TUA)
    align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_left   = Alignment(horizontal="left",   vertical="center")
    thin_border  = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin")
    )

    for cell in ws[1]:
        cell.font      = font_header
        cell.fill      = fill_header
        cell.alignment = align_center
        cell.border    = thin_border

    n_rows = ws.max_row
    n_cols = ws.max_column
    header_vals = [ws.cell(row=1, column=c).value for c in range(1, n_cols + 1)]

    for row_idx in range(2, n_rows + 1):
        fill_row = PatternFill("solid", start_color=ABU_TERANG if (row_idx % 2 == 0) else BIRU_MUDA)
        for col_idx in range(1, n_cols + 1):
            cell        = ws.cell(row=row_idx, column=col_idx)
            cell.border = thin_border
            cell.fill   = fill_row
            col_name    = header_vals[col_idx - 1]

            if col_name == "Week_End":
                cell.number_format = "DD/MM/YYYY"
                cell.alignment     = align_center
            elif col_name == "Population_Density":
                cell.number_format = "#,##0.00"
                cell.alignment     = align_center
            elif col_name in ["Total_TB_Cases", "Total_HIV", "Total_DM", "Tahun", "Bulan", "Minggu"]:
                cell.number_format = "#,##0"
                cell.alignment     = align_center
            else:
                cell.alignment     = align_left

    lebar_kolom = {
        "Week_End":           16,
        "Total_TB_Cases":     18,
        "Total_HIV":          14,
        "Total_DM":           14,
        "Population_Density": 20,
        "Tahun":              10,
        "Bulan":              10,
        "Minggu":             12,
    }
    for col_idx, col_name in enumerate(header_vals, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = lebar_kolom.get(col_name, 14)

    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"

    ws_stat = wb.create_sheet("Statistik_Ringkasan")
    thn_min, thn_max = int(df["Tahun"].min()), int(df["Tahun"].max())
    stat_rows = [
        [f"STATISTIK RINGKASAN DATASET MINGGUAN TB BINTAN ({thn_min}-{thn_max})", ""],
        ["", ""],
        ["Parameter", "Nilai"],
        ["Total Minggu dalam Dataset",       len(df)],
        ["Rentang Waktu Mulai (Week_End)",   str(df["Week_End"].min().date())],
        ["Rentang Waktu Selesai (Week_End)", str(df["Week_End"].max().date())],
        ["Total Kasus TB (seluruh periode)", int(df["Total_TB_Cases"].sum())],
        ["Rata-rata Kasus per Minggu",       round(df["Total_TB_Cases"].mean(), 2)],
        ["Minggu Kasus Tertinggi",           str(df.loc[df["Total_TB_Cases"].idxmax(), "Week_End"].date())],
        ["Jumlah Kasus Tertinggi/Minggu",    int(df["Total_TB_Cases"].max())],
        ["Total Kasus HIV+",                 int(df["Total_HIV"].sum())],
        ["Total Kasus DM+",                  int(df["Total_DM"].sum())],
        ["", ""],
        ["Distribusi per Tahun", ""],
    ]

    for r in stat_rows:
        ws_stat.append(r)

    for tahun, grp in df.groupby("Tahun"):
        ws_stat.append([
            f"  Tahun {tahun}",
            f"{int(grp['Total_TB_Cases'].sum())} kasus ({len(grp)} minggu) | Kepadatan: {grp['Population_Density'].iloc[0]} jiwa/km²"
        ])

    ws_stat.column_dimensions["A"].width = 40
    ws_stat.column_dimensions["B"].width = 55
    ws_stat["A1"].font = Font(name="Arial", bold=True, size=13, color=BIRU_TUA)

    for row in ws_stat.iter_rows():
        for cell in row:
            cell.font      = Font(name="Arial", size=10)
            cell.alignment = Alignment(horizontal="left", vertical="center")
            if cell.row == 3:
                cell.font = Font(name="Arial", bold=True, size=10, color=PUTIH)
                cell.fill = PatternFill("solid", start_color=BIRU_TUA)

    wb.save(output_path)
    print(f"  ✓ File berhasil disimpan: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# pipeline utama
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "█"*60)
    print("  PIPELINE PREPROCESSING DATA TB BINTAN (WEEKLY)")
    print("█"*60)

    daftar_file = pilih_file_register_tb(INPUT_DIR)
    if not daftar_file:
        raise RuntimeError("Tidak ada file register TB yang valid untuk diproses!")

    print(f"\n  File terpilih ({len(daftar_file)} file):")
    for path_penuh, tahun in daftar_file:
        print(f"    • Tahun {tahun} → {os.path.basename(path_penuh)}")

    semua_df = []
    for path_penuh, tahun in daftar_file:
        df_bersih = muat_dan_bersihkan(path_penuh, tahun)
        semua_df.append(df_bersih)

    df_gabungan = pd.concat(semua_df, ignore_index=True).sort_values("Tanggal").reset_index(drop=True)
    print(f"\n  ✓ Total baris data mentah gabungan: {len(df_gabungan)}")

    max_tahun = max(thn for _, thn in daftar_file)
    df_weekly = resample_weekly(df_gabungan, max_tahun_data=max_tahun)

    kolom_final = [
        "Week_End", "Total_TB_Cases", "Total_HIV",
        "Total_DM", "Population_Density", "Tahun", "Bulan", "Minggu"
    ]
    df_weekly = df_weekly[kolom_final]

    print(f"\n{'='*60}")
    print("  PREVIEW DATASET MINGGUAN FINAL (10 baris pertama):")
    print("="*60)
    print(df_weekly.head(10).to_string(index=False))

    export_ke_excel(df_weekly, OUTPUT_FILE)

    print("\n" + "█"*60)
    print("  PIPELINE SELESAI ✓")
    print(f"  Output: {OUTPUT_FILE}")
    print("█"*60 + "\n")

    return df_weekly


if __name__ == "__main__":
    df_final = main()