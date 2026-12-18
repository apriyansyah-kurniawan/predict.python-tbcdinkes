import os
import re
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from statsmodels.tsa.arima.model import ARIMA

import hybrid_arima_gru_lstm as hy

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "Output")
CSV_HYBRID = os.path.join(OUTPUT_DIR, "Dataset_Ready_for_Hybrid.csv")
OUT_CSV = os.path.join(OUTPUT_DIR, "Validasi_Eksternal_2025_2026.csv")
OUT_PLOT = os.path.join(OUTPUT_DIR, "Plot_7_Validasi_Eksternal_2025_2026.png")

SHEET_TBC07 = "TB07 SO Blok2 Kab"
FILE_2025 = os.path.join(BASE_DIR, "Kab_Bintan_TERDUGA_Januari-Desember_2025.xlsx")
FILE_2026 = os.path.join(BASE_DIR, "Kab_Bintan_TERDUGA_Januari-Agustus_2026.xlsx")

ORDER_ARIMA = (2, 1, 4)
TREND_ARIMA = "n"
N_MINGGU_2025 = 52
N_MINGGU_2026 = 35
ASAL_HISTORI = pd.Timestamp("2024-12-31")

# Arsitektur Hybrid ARIMA-GRU terpilih (88.193 parameter pada Metrics_Summary).
GRU_CFG = {"lookback": 8, "h1": 128, "h2": 64, "dropout": 0.15, "lr": 0.0005}
N_PARAM_GRU = 88193

INDIKATOR_TARGET = (
    ("1", "jumlah seluruh terduga"),
)

C_AKTUAL = "#1A2F5A"
C_HYBRID = "#E74C3C"
C_GRID = "#EEF2F7"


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
    if not teks or teks in {"-", "–"}:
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


def ekstrak_aktual_tbc07(path: str) -> dict:
    """Ambil Total untuk indikator Jumlah seluruh terduga TBC."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Laporan TBC.07 tidak ditemukan: {path}")

    wb = load_workbook(path, data_only=True, read_only=True)
    try:
        if SHEET_TBC07 not in wb.sheetnames:
            raise ValueError(
                f"Sheet {SHEET_TBC07!r} tidak ada di {os.path.basename(path)}. "
                f"Sheet tersedia: {wb.sheetnames}"
            )
        ws = wb[SHEET_TBC07]
        baris = [list(row) for row in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    periode = ""
    for row in baris:
        for sel in row:
            cocok = re.search(r"Periode\s*:\s*(.+)", _teks(sel), flags=re.IGNORECASE)
            if cocok:
                periode = cocok.group(1).strip()

    indeks_header = None
    kol_total = None
    for i, row in enumerate(baris):
        posisi = {}
        for j, sel in enumerate(row):
            kunci = _teks(sel).lower()
            if kunci in {"l", "p", "total"}:
                posisi[kunci] = j
        if {"l", "p", "total"} <= posisi.keys():
            indeks_header = i
            kol_total = posisi["total"]
            break
    if indeks_header is None:
        raise ValueError(f"Header L/P/Total tidak ditemukan: {os.path.basename(path)}")

    temuan = {}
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
        kode = ""
        cocok_kode = re.match(r"(\d+)\s*[\.\)]", label)
        if cocok_kode:
            kode = cocok_kode.group(1)

        dipilih = None
        for kode_target, fragmen in INDIKATOR_TARGET:
            if kode == kode_target and fragmen in rendah:
                dipilih = kode_target
                break
        if dipilih is None or dipilih in temuan:
            continue
        if kol_total >= len(row):
            raise ValueError(f"Kolom Total di luar baris: {label}")
        total = _angka(row[kol_total])
        if total is None:
            raise ValueError(f"Total kosong untuk {label!r} di {os.path.basename(path)}")
        temuan[dipilih] = {
            "Indikator": re.sub(r"^\d+\s*[\.\)]\s*", "", label),
            "Aktual_TBC07": int(total),
            "Periode_Laporan": periode,
        }

    hilang = [kode for kode, _ in INDIKATOR_TARGET if kode not in temuan]
    if hilang:
        raise ValueError(
            f"Indikator {hilang} tidak ditemukan di {os.path.basename(path)}"
        )
    return temuan


def _jendela(Xsc, lookback):
    xs, ys = [], []
    for t in range(lookback, len(Xsc)):
        xs.append(Xsc[t - lookback:t, :])
        ys.append(Xsc[t, hy.TARGET_IDX])
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _pisah_train_val(Xw, yw):
    n_val = max(1, int(len(Xw) * hy.VAL_RATIO))
    if len(Xw) - n_val < 1:
        n_val = max(1, len(Xw) // 5)
    return Xw[:-n_val], yw[:-n_val], Xw[-n_val:], yw[-n_val:]


def latih_gru(df: pd.DataFrame):
    """Latih Hybrid ARIMA-GRU pada 80% awal, scaler hanya dari bagian itu."""
    n_train = int(len(df) * hy.TRAIN_RATIO)
    if n_train < GRU_CFG["lookback"] + 20:
        raise RuntimeError("Sampel train terlalu pendek untuk lookback GRU.")

    X_raw = df[hy.FEATURES].to_numpy(dtype=float)
    scaler = hy.MinMaxScaler().fit(X_raw[:n_train])
    X_tr = scaler.transform(X_raw[:n_train])
    Xw, yw = _jendela(X_tr, GRU_CFG["lookback"])
    Xf, yf, Xv, yv = _pisah_train_val(Xw, yw)

    np.random.seed(42)
    model = hy.build_gru_model(
        in_dim=len(hy.FEATURES),
        h1=GRU_CFG["h1"],
        h2=GRU_CFG["h2"],
        dropout=GRU_CFG["dropout"],
        lr=GRU_CFG["lr"],
    )
    n_param = hy.count_params(model)
    if n_param != N_PARAM_GRU:
        raise RuntimeError(
            f"Jumlah parameter GRU {n_param} tidak sama dengan model terbaik {N_PARAM_GRU}."
        )
    model, detik = hy.latih(model, "HYBRID ARIMA-GRU", Xf, yf, Xv, yv)
    return model, scaler, n_train, detik


def proyeksi_rekursif(df: pd.DataFrame, model, scaler) -> pd.DataFrame:
    """Multi-step ARIMA + koreksi residual GRU rekursif, 87 minggu."""
    histori = df.loc[df.index <= ASAL_HISTORI].copy()
    if histori.empty or histori.index.max().year != 2024:
        raise RuntimeError("Histori tidak berakhir pada minggu terakhir 2024.")

    n_train = int(len(df) * hy.TRAIN_RATIO)
    y_train = df["Total_TB_Cases"].iloc[:n_train].to_numpy(dtype=float)
    if df.index[n_train - 1] > ASAL_HISTORI:
        raise RuntimeError("Sampel estimasi ARIMA melewati akhir 2024.")

    y_histori = histori["Total_TB_Cases"].to_numpy(dtype=float)
    res_train = ARIMA(y_train, order=ORDER_ARIMA, trend=TREND_ARIMA).fit(
        method_kwargs={"maxiter": 500}
    )
    if not bool(res_train.mle_retvals.get("converged", False)):
        raise RuntimeError("ARIMA(2, 1, 4) trend='n' tidak konvergen pada sampel train.")
    res_asal = res_train.apply(y_histori)

    n_ahead = N_MINGGU_2025 + N_MINGGU_2026
    arima_fc = np.asarray(res_asal.forecast(n_ahead), dtype=float).reshape(-1)
    if len(arima_fc) != n_ahead or not np.all(np.isfinite(arima_fc)):
        raise RuntimeError("Proyeksi ARIMA multi-step tidak lengkap atau tidak finite.")

    minggu = pd.date_range(
        histori.index.max() + pd.Timedelta(weeks=1),
        periods=n_ahead,
        freq="W-SUN",
    )
    if len(minggu) != n_ahead or minggu[N_MINGGU_2025 - 1].year != 2025 or minggu[-1].year != 2026:
        raise RuntimeError(
            f"Kalender horison tidak sesuai: {minggu[0].date()} s/d {minggu[-1].date()}"
        )

    kovariat_2024 = histori.loc[
        histori.index.year == 2024, ["Total_HIV", "Total_DM", "Population_Density"]
    ].to_numpy(dtype=float)
    if len(kovariat_2024) != N_MINGGU_2025:
        raise RuntimeError(
            f"Pola musiman 2024 harus 52 minggu, ketemu {len(kovariat_2024)}."
        )
    kovariat = np.vstack([kovariat_2024, kovariat_2024[:N_MINGGU_2026]])

    X_histori = scaler.transform(histori[hy.FEATURES].to_numpy(dtype=float))
    lookback = GRU_CFG["lookback"]
    if len(X_histori) < lookback:
        raise RuntimeError("Histori lebih pendek daripada lookback GRU.")
    jendela = X_histori[-lookback:].copy()

    resid_hat = np.empty(n_ahead, dtype=float)
    hybrid = np.empty(n_ahead, dtype=float)
    for t in range(n_ahead):
        pred_skala = float(np.asarray(model.predict_one(jendela, training=False)).reshape(-1)[0])
        resid_hat[t] = float(scaler.inv_target(np.array([pred_skala]))[0])
        hybrid[t] = max(0.0, float(arima_fc[t]) + resid_hat[t])
        mentah = np.array(
            [[resid_hat[t], kovariat[t, 0], kovariat[t, 1], kovariat[t, 2]]],
            dtype=float,
        )
        berikut = scaler.transform(mentah)[0]
        jendela = np.vstack([jendela[1:], berikut])

    periode = np.array(
        ["Januari–Desember 2025"] * N_MINGGU_2025
        + ["Januari–Agustus 2026"] * N_MINGGU_2026
    )
    return pd.DataFrame(
        {
            "Week_End": minggu,
            "Periode": periode,
            "ARIMA_Predicted": arima_fc,
            "Residual_GRU": resid_hat,
            "Hybrid_Predicted": hybrid,
        }
    )


def tabel_perbandingan(aktual_2025: dict, aktual_2026: dict, mingguan: pd.DataFrame) -> pd.DataFrame:
    ringkas = []
    sumber = {
        "Januari–Desember 2025": (FILE_2025, aktual_2025, N_MINGGU_2025),
        "Januari–Agustus 2026": (FILE_2026, aktual_2026, N_MINGGU_2026),
    }
    for periode, (path, aktual, n_minggu) in sumber.items():
        blok = mingguan.loc[mingguan["Periode"] == periode]
        if len(blok) != n_minggu:
            raise RuntimeError(f"Jumlah minggu {periode} = {len(blok)}, diharapkan {n_minggu}.")
        prediksi = float(blok["Hybrid_Predicted"].sum())
        info = aktual["1"]
        aktual_n = int(info["Aktual_TBC07"])
        selisih = aktual_n - prediksi
        ape = abs(selisih) / abs(aktual_n) * 100.0 if aktual_n != 0 else np.nan
        ringkas.append({
            "Periode": periode,
            "N_Minggu": n_minggu,
            "Minggu_Awal": blok["Week_End"].iloc[0].strftime("%Y-%m-%d"),
            "Minggu_Akhir": blok["Week_End"].iloc[-1].strftime("%Y-%m-%d"),
            "Kode_Indikator": "1",
            "Indikator": info["Indikator"],
            "Aktual_TBC07": aktual_n,
            "Prediksi_Hybrid": round(prediksi, 2),
            "Selisih_Kasus": round(selisih, 2),
            "APE_Persen": round(float(ape), 2),
            "Sumber_File": os.path.basename(path),
        })

    # Baris akumulasi total 87 minggu (Januari 2025 - Agustus 2026)
    tot_aktual = sum(r["Aktual_TBC07"] for r in ringkas)
    tot_pred = sum(r["Prediksi_Hybrid"] for r in ringkas)
    tot_selisih = tot_aktual - tot_pred
    tot_ape = abs(tot_selisih) / abs(tot_aktual) * 100.0
    ringkas.append({
        "Periode": "Akumulasi Jan 2025–Agu 2026",
        "N_Minggu": N_MINGGU_2025 + N_MINGGU_2026,
        "Minggu_Awal": ringkas[0]["Minggu_Awal"],
        "Minggu_Akhir": ringkas[-1]["Minggu_Akhir"],
        "Kode_Indikator": "1",
        "Indikator": ringkas[0]["Indikator"],
        "Aktual_TBC07": tot_aktual,
        "Prediksi_Hybrid": round(tot_pred, 2),
        "Selisih_Kasus": round(tot_selisih, 2),
        "APE_Persen": round(float(tot_ape), 2),
        "Sumber_File": "Gabungan TBC.07 (2025 & 2026)",
    })
    return pd.DataFrame(ringkas)


def gambar_perbandingan(tabel: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.patch.set_facecolor("#F5F7FA")

    sub_periode = tabel.iloc[:2].reset_index(drop=True)
    sub_total = tabel.iloc[2:].reset_index(drop=True)

    konfig_panel = [
        (axes[0], sub_periode, ["2025\n(52 minggu)", "Jan–Agu 2026\n(35 minggu)"], "Perbandingan Per Periode Laporan"),
        (axes[1], sub_total, ["Total Akumulasi\n(87 minggu)"], "Akumulasi Keseluruhan (2025–Agu 2026)"),
    ]

    for ax, sub, xlabels, judul in konfig_panel:
        x = np.arange(len(sub))
        lebar = 0.34
        b1 = ax.bar(
            x - lebar / 2, sub["Aktual_TBC07"], lebar,
            color=C_AKTUAL, label="Aktual TBC.07", zorder=3,
        )
        b2 = ax.bar(
            x + lebar / 2, sub["Prediksi_Hybrid"], lebar,
            color=C_HYBRID, label="Prediksi Hybrid ARIMA-GRU", zorder=3,
        )
        for bar, nilai in zip(b1, sub["Aktual_TBC07"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{int(nilai):,}".replace(",", "."),
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_AKTUAL,
            )
        for bar, nilai, ape in zip(b2, sub["Prediksi_Hybrid"], sub["APE_Persen"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{nilai:,.0f}\n(APE {ape:.2f}%)".replace(",", "."),
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_HYBRID,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.5)
        ax.set_title(judul, fontsize=11.5, fontweight="bold", color=C_AKTUAL, pad=10)
        ax.set_ylabel("Jumlah Terduga TBC", fontsize=9.5, color="#444")
        ax.set_facecolor(C_GRID)
        ax.grid(True, axis="y", color="white", lw=0.9)
        for spine in ax.spines.values():
            spine.set_color("#CED4DA")
        ax.legend(fontsize=8.5, framealpha=0.92, loc="upper right")
        tertinggi = float(max(sub["Aktual_TBC07"].max(), sub["Prediksi_Hybrid"].max()))
        ax.set_ylim(0, tertinggi * 1.25)

    fig.suptitle(
        "Validasi Eksternal Jumlah Seluruh Terduga TBC — Aktual TBC.07 vs Hybrid ARIMA-GRU",
        fontsize=13, fontweight="bold", color=C_AKTUAL,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_PLOT, dpi=150, bbox_inches="tight", facecolor="#F5F7FA")
    plt.close(fig)


def main():
    print("=" * 68)
    print("  VALIDASI EKSTERNAL HYBRID ARIMA-GRU — 2025 & JAN–AGU 2026")
    print("=" * 68)

    aktual_2025 = ekstrak_aktual_tbc07(FILE_2025)
    aktual_2026 = ekstrak_aktual_tbc07(FILE_2026)
    print(f"  TBC.07 2025 terduga = {aktual_2025['1']['Aktual_TBC07']:,}")
    print(f"  TBC.07 2026 terduga = {aktual_2026['1']['Aktual_TBC07']:,}")

    if not os.path.isfile(CSV_HYBRID):
        raise FileNotFoundError(f"Dataset hybrid tidak ditemukan: {CSV_HYBRID}")
    df = pd.read_csv(CSV_HYBRID)
    if "Week_End" not in df.columns:
        raise KeyError("Kolom Week_End tidak ada di Dataset_Ready_for_Hybrid.csv")
    df["Week_End"] = pd.to_datetime(df["Week_End"], errors="coerce")
    df = df.dropna(subset=["Week_End"]).set_index("Week_End").sort_index()
    hilang = [k for k in hy.FEATURES + ["Total_TB_Cases"] if k not in df.columns]
    if hilang:
        raise KeyError(f"Kolom wajib hilang: {hilang}")

    print("\n[1/3] Melatih bobot Hybrid ARIMA-GRU (seed 42, arsitektur terbaik)...")
    model, scaler, n_train, detik = latih_gru(df)
    print(f"   - Parameter GRU : {N_PARAM_GRU:,}")
    print(f"   - Sampel train  : {n_train} minggu (berakhir {df.index[n_train - 1].date()})")
    print(f"   - Waktu latih   : {detik:.1f} dtk")

    print("\n[2/3] Proyeksi rekursif 52 + 35 minggu dari akhir 2024...")
    mingguan = proyeksi_rekursif(df, model, scaler)
    print(f"   - Asal histori  : {df.loc[df.index <= ASAL_HISTORI].index.max().date()}")
    print(f"   - Horison       : {mingguan['Week_End'].iloc[0].date()} "
          f"s/d {mingguan['Week_End'].iloc[-1].date()}")
    for periode, n in (("Januari–Desember 2025", N_MINGGU_2025), ("Januari–Agustus 2026", N_MINGGU_2026)):
        blok = mingguan.loc[mingguan["Periode"] == periode, "Hybrid_Predicted"]
        print(f"   - {periode}: {n} minggu, jumlah hybrid = {blok.sum():,.2f}")

    print("\n[3/3] Membandingkan dengan TBC.07 dan menyimpan output...")
    tabel = tabel_perbandingan(aktual_2025, aktual_2026, mingguan)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tabel.to_csv(OUT_CSV, index=False, encoding="utf-8")
    gambar_perbandingan(tabel)

    if not os.path.isfile(OUT_CSV) or os.path.getsize(OUT_CSV) == 0:
        raise RuntimeError(f"CSV gagal tersimpan: {OUT_CSV}")
    if not os.path.isfile(OUT_PLOT) or os.path.getsize(OUT_PLOT) == 0:
        raise RuntimeError(f"Grafik gagal tersimpan: {OUT_PLOT}")

    print("-" * 68)
    print(tabel.to_string(index=False))
    print("-" * 68)
    print(f"  Tersimpan: {OUT_CSV}")
    print(f"  Tersimpan: {OUT_PLOT}")
    print("=" * 68)
    return tabel


if __name__ == "__main__":
    main()