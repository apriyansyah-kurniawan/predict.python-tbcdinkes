"""
Seleksi orde ARIMA berbasis AIC untuk data mingguan TB Bintan.
Dilengkapi dialog pemilih file Excel + fallback otomatis.
"""

import os
import warnings
import itertools
import numpy as np
import pandas as pd

try:
    import tkinter as tk
    from tkinter import filedialog
    HAS_TKINTER = True
except ImportError:
    HAS_TKINTER = False

try:
    import pmdarima as pm
    HAS_PMDARIMA = True
except ImportError:
    HAS_PMDARIMA = False
    from statsmodels.tsa.arima.model import ARIMA as SM_ARIMA

warnings.filterwarnings("ignore")

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(BASE_DIR, "Final_Dataset_TB_Bintan_Weekly.xlsx")
SHEET_NAME   = "Data_Mingguan_TB"
OUTPUT_LOG   = os.path.join(BASE_DIR, "arima_selection_log.txt")
TRAIN_RATIO  = 0.80


def pilih_file_excel(default_path: str) -> str:
    if os.environ.get("TB_PIPELINE_AUTO", "").strip().lower() in {"1", "true", "yes", "y"}:
        return default_path
    if HAS_TKINTER:
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                initialdir=os.path.dirname(default_path),
                title="Pilih File Dataset Mingguan TB (.xlsx)",
                filetypes=[("Excel Files", "*.xlsx *.xls"), ("All Files", "*.*")],
            )
            root.destroy()
            if path:
                return path
        except Exception:
            pass
    return default_path


def main():
    input_file = pilih_file_excel(DEFAULT_FILE)
    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f"File tidak ditemukan: {input_file}\n"
            "Jalankan preprocess_tb_bintan.py terlebih dahulu."
        )

    print(f"Memuat file: {input_file}")
    xl = pd.ExcelFile(input_file)
    sheet_aktif = SHEET_NAME if SHEET_NAME in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(input_file, sheet_name=sheet_aktif)

    date_col = next((c for c in ["Week_End", "Tanggal", "Date", "tanggal"] if c in df.columns), None)
    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

    if "Total_TB_Cases" not in df.columns:
        raise KeyError(
            "Kolom 'Total_TB_Cases' tidak ditemukan di sheet. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    n_total = len(df)
    n_train = int(n_total * TRAIN_RATIO)
    y_train = df["Total_TB_Cases"].astype(float).values[:n_train]

    output = []
    output.append("\n=============== ARIMA MINGGUAN TB BINTAN ===============")
    output.append(f"File Sumber                 : {os.path.basename(input_file)}")
    output.append(f"Total dataset               : {n_total} minggu")
    output.append(f"Data training seleksi (80%) : {n_train} minggu")
    if date_col is not None:
        output.append(f"Rentang training            : {df[date_col].iloc[0].date()} s/d {df[date_col].iloc[n_train - 1].date()}")

    if HAS_PMDARIMA:
        model = pm.auto_arima(
            y_train,
            start_p=0,
            start_q=0,
            max_p=5,
            max_q=5,
            d=None,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=True,
        )
        output.append(f"Model terbaik (AIC)         : ARIMA{model.order}")
        output.append(f"AIC                         : {model.aic():.4f}")
        output.append("Ringkasan model:\n")
        output.append(str(model.summary()))
    else:
        best_aic   = np.inf
        best_order = (1, 1, 1)
        best_res   = None
        for p, d, q in itertools.product(range(0, 6), range(0, 3), range(0, 6)):
            try:
                res = SM_ARIMA(y_train, order=(p, d, q)).fit()
                if res.aic < best_aic:
                    best_aic   = res.aic
                    best_order = (p, d, q)
                    best_res   = res
            except Exception:
                continue
        output.append(f"Model terbaik (AIC)         : ARIMA{best_order}")
        output.append(f"AIC                         : {best_aic:.4f}")
        if best_res is not None:
            output.append("Ringkasan model:\n")
            output.append(str(best_res.summary()))

    out_text = "\n".join(output) + "\n"

    with open(OUTPUT_LOG, "w", encoding="utf-8") as f:
        f.write(out_text)

    print(out_text)
    print(f"Seleksi ARIMA selesai. Log tersimpan di: {OUTPUT_LOG}")


if __name__ == "__main__":
    main()