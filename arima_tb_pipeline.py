import os
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm, chi2
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(BASE_DIR, "Output")
INPUT_FILE   = os.path.join(BASE_DIR, "Final_Dataset_TB_Bintan_Weekly.xlsx")
OUTPUT_CSV   = os.path.join(OUTPUT_DIR, "Dataset_Ready_for_Hybrid.csv")
OUTPUT_PLOT1 = os.path.join(OUTPUT_DIR, "Plot_1_Stationarity_Analysis.png")
OUTPUT_PLOT2 = os.path.join(OUTPUT_DIR, "Plot_2_ARIMA_Results.png")
SHEET_NAME   = "Data_Mingguan_TB"
TRAIN_RATIO  = 0.80

WARNA_ACTUAL = "#1F4E79"
WARNA_PRED   = "#E74C3C"
WARNA_RESID  = "#27AE60"
WARNA_DIFF   = "#8E44AD"
WARNA_GRID   = "#ECEFF1"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "█" * 65)
    print("  PIPELINE ARIMA MINGGUAN — TB KABUPATEN BINTAN")
    print("█" * 65)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"File tidak ditemukan: {INPUT_FILE}")

    print(f"\n[1/7] Memuat dataset mingguan: {os.path.basename(INPUT_FILE)}...")
    xl = pd.ExcelFile(INPUT_FILE)
    sheet_aktif = SHEET_NAME if SHEET_NAME in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(INPUT_FILE, sheet_name=sheet_aktif)

    date_col = next((c for c in ["Week_End", "Tanggal", "Date", "tanggal"] if c in df.columns), None)
    if date_col is None:
        raise KeyError(f"Kolom tanggal tidak ditemukan. Kolom tersedia: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df.index.name = "Week_End"

    y       = df["Total_TB_Cases"].values.astype(float)
    n_obs   = len(y)
    n_train = int(n_obs * TRAIN_RATIO)
    y_train = y[:n_train]
    tanggal = df.index

    print(f"   ✓ Total minggu      : {n_obs} minggu (Train: {n_train}, Test: {n_obs - n_train})")
    print(f"   ✓ Rentang tanggal   : {tanggal.min().date()} s/d {tanggal.max().date()}")

    print("\n[2/7] Uji Stasionaritas — Augmented Dickey-Fuller (ADF)...")
    print("─" * 65)

    def hitung_acf(x, n_lag):
        x_dm = x - np.mean(x)
        var  = np.sum(x_dm**2) / len(x)
        acf_vals = np.zeros(n_lag + 1)
        for lag in range(n_lag + 1):
            acf_vals[lag] = np.mean(x_dm[:len(x)-lag] * x_dm[lag:]) / var if var > 0 else 0
        return acf_vals

    def hitung_pacf(x, n_lag):
        pacf_vals = np.zeros(n_lag + 1)
        pacf_vals[0] = 1.0
        acf = hitung_acf(x, n_lag)
        for m in range(1, n_lag + 1):
            R = np.array([[acf[abs(i-j)] for j in range(m)] for i in range(m)])
            r = acf[1:m+1]
            try:
                phi = np.linalg.solve(R, r)
                pacf_vals[m] = phi[-1]
            except np.linalg.LinAlgError:
                pacf_vals[m] = 0
        return pacf_vals

    def ljung_box_test(resid, lags=10, df_adj=0):
        n = len(resid)
        acf_r = hitung_acf(resid, lags)
        q_stat = n * (n + 2) * sum((acf_r[k]**2) / (n - k) for k in range(1, lags + 1))
        dof = max(1, lags - df_adj)
        p_val = 1.0 - chi2.cdf(q_stat, df=dof)
        return round(float(q_stat), 4), round(float(p_val), 4)

    def adf_test(seri, maxlag=None):
        n = len(seri)
        if maxlag is None:
            maxlag = int(np.ceil(12 * (n / 100) ** 0.25))

        dy = np.diff(seri)
        best_aic = np.inf
        best_lag = 0

        for k in range(0, maxlag + 1):
            n_eff = n - k - 1
            if n_eff < 10:
                break
            X_cols = [np.ones(n_eff), seri[k:n-1]]
            for i in range(1, k + 1):
                X_cols.append(dy[k-i:n-1-i])
            X    = np.column_stack(X_cols)
            dy_t = dy[k:]
            try:
                b, _, _, _ = np.linalg.lstsq(X, dy_t, rcond=None)
                resid = dy_t - X @ b
                s2    = np.sum(resid**2) / (n_eff - X.shape[1])
                aic_k = n_eff * np.log(s2) + 2 * (k + 2)
                if aic_k < best_aic:
                    best_aic = aic_k
                    best_lag = k
            except Exception:
                continue

        k = best_lag
        n_eff = n - k - 1
        X_cols = [np.ones(n_eff), seri[k:n-1]]
        for i in range(1, k + 1):
            X_cols.append(dy[k-i:n-1-i])
        X    = np.column_stack(X_cols)
        dy_t = dy[k:]

        b, _, _, _ = np.linalg.lstsq(X, dy_t, rcond=None)
        resid   = dy_t - X @ b
        s2      = np.sum(resid**2) / (n_eff - X.shape[1])
        XtX_inv = np.linalg.pinv(X.T @ X)
        se      = np.sqrt(s2 * np.diag(XtX_inv))
        tau     = b[1] / se[1]

        QUANTILE_COEFS = {
            0.01 : (-3.4336, -5.9990, -29.25),
            0.025: (-3.1194, -4.152,  -14.11),
            0.05 : (-2.8621, -2.738,   -8.36),
            0.10 : (-2.5671, -1.438,   -4.48),
            0.20 : (-2.2282, -0.721,   -1.70),
            0.50 : (-1.6219,  0.336,    0.77),
            0.90 : (-0.6213,  1.680,    3.41),
        }

        def cv_at_n(n_val, coefs):
            b0, b1, b2 = coefs
            return b0 + b1/n_val + b2/(n_val**2)

        taus = sorted([(cv_at_n(n_eff, c), q) for q, c in QUANTILE_COEFS.items()])
        tau_vals = [t for t, _ in taus]
        q_vals   = [q for _, q in taus]

        pvalue = float(np.clip(np.interp(tau, tau_vals, q_vals), 0.001, 0.999))
        return {
            "stat"      : round(tau, 4),
            "pvalue"    : round(pvalue, 4),
            "lag"       : k,
            "n_obs"     : n_eff,
            "crit_1pct" : round(cv_at_n(n_eff, QUANTILE_COEFS[0.01]), 4),
            "crit_5pct" : round(cv_at_n(n_eff, QUANTILE_COEFS[0.05]), 4),
            "crit_10pct": round(cv_at_n(n_eff, QUANTILE_COEFS[0.10]), 4),
        }

    def cetak_hasil_adf(hasil, judul="Data Original"):
        print(f"\n  ┌─ Uji ADF: {judul} {'─'*(40-len(judul))}┐")
        print(f"  │  Statistik Uji (τ)     : {hasil['stat']:<10}          │")
        print(f"  │  p-value               : {hasil['pvalue']:<10}          │")
        print(f"  │  Lag yang digunakan    : {hasil['lag']:<10}          │")
        print(f"  │  Jumlah observasi      : {hasil['n_obs']:<10}          │")
        print(f"  │  Nilai Kritis 1%       : {hasil['crit_1pct']:<10}          │")
        print(f"  │  Nilai Kritis 5%       : {hasil['crit_5pct']:<10}          │")
        print(f"  │  Nilai Kritis 10%      : {hasil['crit_10pct']:<10}          │")
        if hasil['pvalue'] < 0.05:
            print(f"  │  Keputusan : ✅ TOLAK H₀ → Data STASIONER (p < 0.05) │")
        else:
            print(f"  │  Keputusan : ❌ GAGAL TOLAK H₀ → TIDAK STASIONER      │")
        print(f"  └{'─'*55}┘")

    hasil_adf_orig = adf_test(y_train)
    cetak_hasil_adf(hasil_adf_orig, "Data Train Original (d=0)")

    if hasil_adf_orig["pvalue"] < 0.05:
        d_optimal = 0
        print("\n  → d = 0 (data train sudah stasioner, tidak perlu differencing)")
    else:
        y_diff1 = np.diff(y_train)
        hasil_adf_diff = adf_test(y_diff1)
        cetak_hasil_adf(hasil_adf_diff, "First Difference (d=1)")
        if hasil_adf_diff["pvalue"] < 0.05:
            d_optimal = 1
            print("\n  → d = 1 (stasioner setelah 1× differencing)")
        else:
            d_optimal = 2
            print("\n  → d = 2 (memerlukan 2× differencing)")

    print("\n[3/7] Grid Search AIC — Pemilihan orde ARIMA pada Train Set...")
    print("─" * 65)

    # Konstanta pada model terintegrasi setara linear drift di level.
    # trend='n' jika d > 0; trend='c' hanya jika data sudah stasioner (d = 0).
    trend_arima = "n" if d_optimal > 0 else "c"
    print(f"  Observasi train : {len(y_train)} minggu")
    print(f"  d optimal (ADF) : {d_optimal}")
    print(f"  trend           : '{trend_arima}'")
    print(f"  Grid            : p = 0..5, q = 0..5, d tetap = {d_optimal}")

    best_aic = np.inf
    best_order = None
    best_res = None
    n_gagal = 0

    for p_cand in range(0, 6):
        for q_cand in range(0, 6):
            try:
                kandidat = ARIMA(
                    y_train,
                    order=(p_cand, d_optimal, q_cand),
                    trend=trend_arima,
                ).fit()
            except Exception:
                n_gagal += 1
                continue

            aic_kandidat = float(kandidat.aic)
            if not np.isfinite(aic_kandidat):
                n_gagal += 1
                continue

            print(f"    ARIMA({p_cand}, {d_optimal}, {q_cand})  AIC = {aic_kandidat:.4f}")
            if aic_kandidat < best_aic:
                best_aic = aic_kandidat
                best_order = (p_cand, d_optimal, q_cand)
                best_res = kandidat

    if best_res is None or best_order is None:
        raise RuntimeError("Seluruh kandidat grid search ARIMA gagal di-fit pada y_train.")

    p_opt, d_opt, q_opt = best_order
    print(f"  Kombinasi gagal fit : {n_gagal}")
    print(
        f"  Model terpilih (AIC terendah, train): "
        f"ARIMA({p_opt}, {d_opt}, {q_opt}) [AIC={best_aic:.4f}]"
    )

    print("\n[4/7] Menerapkan parameter train ke seluruh seri (one-step, tanpa leakage)...")
    print("─" * 65)

    # Parameter dikunci dari y_train. apply() hanya memfilter y_full
    # sehingga fittedvalues adalah prediksi one-step-ahead tanpa estimasi ulang.
    res_full = best_res.apply(y)
    y_fit = np.asarray(res_full.fittedvalues, dtype=float).reshape(-1)
    y_residual = np.asarray(res_full.resid, dtype=float).reshape(-1)
    if len(y_fit) != len(y) or len(y_residual) != len(y):
        raise RuntimeError(
            f"Panjang fitted/residual ({len(y_fit)}, {len(y_residual)}) "
            f"tidak sama dengan panjang seri ({len(y)})."
        )

    tidak_valid = ~np.isfinite(y_fit) | ~np.isfinite(y_residual)
    y_fit[tidak_valid] = np.nan
    y_residual[tidak_valid] = np.nan

    arparams = np.asarray(best_res.arparams, dtype=float).reshape(-1)
    maparams = np.asarray(best_res.maparams, dtype=float).reshape(-1)
    params_fit = best_res.params
    if hasattr(params_fit, "index") and "sigma2" in params_fit.index:
        sigma2 = float(params_fit["sigma2"])
    else:
        sigma2 = float(np.asarray(params_fit, dtype=float).reshape(-1)[-1])
    model_terbaik = {
        "p": p_opt,
        "d": d_opt,
        "q": q_opt,
        "trend": trend_arima,
        "arparams": [round(float(v), 4) for v in arparams],
        "maparams": [round(float(v), 4) for v in maparams],
        "aic": round(float(best_res.aic), 4),
        "bic": round(float(best_res.bic), 4),
        "sigma2": round(sigma2, 4),
    }

    def hitung_metrik_subset(y_true, y_pred):
        mask = ~np.isnan(y_pred)
        ya, yp = y_true[mask], y_pred[mask]
        res = ya - yp
        mae   = np.mean(np.abs(res))
        rmse  = np.sqrt(np.mean(res**2))
        wape  = np.sum(np.abs(res)) / (np.sum(np.abs(ya)) + 1e-8) * 100
        smape = np.mean(2 * np.abs(res) / (np.abs(ya) + np.abs(yp) + 1e-8)) * 100
        r2    = 1 - np.sum(res**2) / np.sum((ya - np.mean(ya))**2)
        return {"MAE": mae, "RMSE": rmse, "WAPE": wape, "SMAPE": smape, "R2": r2}

    metrik_test = hitung_metrik_subset(y[n_train:], y_fit[n_train:])

    ringkasan = [
        f"MODEL TERPILIH : ARIMA({p_opt}, {d_opt}, {q_opt})  trend='{model_terbaik['trend']}'",
        f"AIC (Train)    : {model_terbaik['aic']}",
        f"BIC (Train)    : {model_terbaik['bic']}",
        f"arparams       : {model_terbaik['arparams']}",
        f"maparams       : {model_terbaik['maparams']}",
        f"sigma2         : {model_terbaik['sigma2']}",
    ]
    lebar = max(len(baris) for baris in ringkasan)
    print("\n  ┌" + "─" * (lebar + 2) + "┐")
    for baris in ringkasan:
        print(f"  │ {baris.ljust(lebar)} │")
    print("  └" + "─" * (lebar + 2) + "┘\n")

    print("[5/7] Mengekstrak & Menguji Diagnostik Residual...")
    print("─" * 65)

    df["ARIMA_Predicted"] = y_fit
    df["Residual"]        = y_residual

    MAE, RMSE, WAPE, SMAPE, R2 = (
        metrik_test["MAE"], metrik_test["RMSE"],
        metrik_test["WAPE"], metrik_test["SMAPE"], metrik_test["R2"]
    )

    resid_clean = y_residual[~np.isnan(y_residual)]
    lb_stat, lb_pval = ljung_box_test(resid_clean, lags=10, df_adj=p_opt + q_opt)

    print(f"  ╔════════════════════════════════════════════════╗")
    print(f"  ║   METRIK EVALUASI OUT-OF-SAMPLE TEST (20%)     ║")
    print(f"  ╠════════════════════════════════════════════════╣")
    print(f"  ║   MAE   : {MAE:>10.4f} kasus/minggu            ║")
    print(f"  ║   RMSE  : {RMSE:>10.4f} kasus/minggu            ║")
    print(f"  ║   WAPE  : {WAPE:>10.4f} %                         ║")
    print(f"  ║   SMAPE : {SMAPE:>10.4f} %                         ║")
    print(f"  ║   R²    : {R2:>10.4f}                             ║")
    print(f"  ╚════════════════════════════════════════════════╝")

    print(f"\n  Statistik & Diagnostik Residual:")
    print(f"    Mean            : {np.mean(resid_clean):.4f}  (idealnya ≈ 0)")
    print(f"    Std Dev         : {np.std(resid_clean):.4f}")
    print(f"    Ljung-Box Q(10) : {lb_stat:.4f} (p-value = {lb_pval:.4f})")

    print("\n[6/7] Membuat Visualisasi...")
    print("─" * 65)

    FONT_JUDUL = {"fontsize": 13, "fontweight": "bold", "color": "#1F4E79"}
    FONT_LABEL = {"fontsize": 10, "color": "#333333"}
    FONT_TICK  = {"labelsize": 8}

    def style_ax(ax, judul, xlabel="", ylabel=""):
        ax.set_title(judul, **FONT_JUDUL, pad=10)
        ax.set_xlabel(xlabel, **FONT_LABEL)
        ax.set_ylabel(ylabel, **FONT_LABEL)
        ax.tick_params(**FONT_TICK)
        ax.set_facecolor(WARNA_GRID)
        ax.grid(True, alpha=0.6, color="white", linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_color("#CCCCCC")

    fig1 = plt.figure(figsize=(16, 10))
    fig1.patch.set_facecolor("#F8F9FA")
    gs1  = gridspec.GridSpec(2, 2, figure=fig1, hspace=0.42, wspace=0.32)

    ax1a = fig1.add_subplot(gs1[0, :])
    ax1a.fill_between(tanggal, 0, y, alpha=0.15, color=WARNA_ACTUAL)
    ax1a.plot(tanggal, y, color=WARNA_ACTUAL, linewidth=1.6, label="Kasus TB Mingguan")
    ax1a.axhline(np.mean(y), color="orange", linewidth=1.5, linestyle="--",
                 label=f"Rata-rata = {np.mean(y):.1f} kasus/minggu")
    ax1a.axvline(tanggal[n_train], color="red", linewidth=1.3, linestyle=":", label="Batas Train/Test (80/20)")

    style_ax(ax1a, f"Deret Waktu: Total Kasus TB Mingguan (n = {n_obs} minggu)",
             ylabel="Jumlah Kasus / Minggu")
    ax1a.legend(fontsize=9, loc="upper left")

    adf_text = (
        f"ADF Test Train (d=0):\n"
        f"τ = {hasil_adf_orig['stat']:.4f}\n"
        f"p-value = {hasil_adf_orig['pvalue']:.4f}\n"
        f"{'✅ Stasioner' if hasil_adf_orig['pvalue'] < 0.05 else '❌ Non-stasioner'}"
    )
    ax1a.text(0.01, 0.72, adf_text, transform=ax1a.transAxes,
              fontsize=8.5, verticalalignment="top",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#1F4E79", alpha=0.9))

    n_lag_plot = 26
    lags = np.arange(0, n_lag_plot + 1)
    ci95 = 1.96 / np.sqrt(n_train)

    ax1b = fig1.add_subplot(gs1[1, 0])
    acf_vals = hitung_acf(y_train, n_lag_plot)
    ax1b.bar(lags[1:], acf_vals[1:], color=WARNA_ACTUAL, alpha=0.7, width=0.7)
    ax1b.axhline(0,    color="black", linewidth=0.8)
    ax1b.axhline( ci95, color="red", linewidth=1, linestyle="--", label=f"±95% CI (±{ci95:.3f})")
    ax1b.axhline(-ci95, color="red", linewidth=1, linestyle="--")
    style_ax(ax1b, "ACF — Autocorrelation Function (Train)", xlabel="Lag (minggu)", ylabel="Korelasi")
    ax1b.set_xlim(-0.5, n_lag_plot + 0.5)
    ax1b.legend(fontsize=8)

    ax1c = fig1.add_subplot(gs1[1, 1])
    pacf_vals = hitung_pacf(y_train, n_lag_plot)
    ax1c.bar(lags[1:], pacf_vals[1:], color=WARNA_DIFF, alpha=0.7, width=0.7)
    ax1c.axhline(0,     color="black", linewidth=0.8)
    ax1c.axhline( ci95, color="red", linewidth=1, linestyle="--", label=f"±95% CI (±{ci95:.3f})")
    ax1c.axhline(-ci95, color="red", linewidth=1, linestyle="--")
    style_ax(ax1c, "PACF — Partial Autocorrelation Function (Train)", xlabel="Lag (minggu)", ylabel="Korelasi Parsial")
    ax1c.set_xlim(-0.5, n_lag_plot + 0.5)
    ax1c.legend(fontsize=8)

    fig1.suptitle(
        f"ANALISIS STASIONARITAS — Kasus TB Mingguan Kab. Bintan\n"
        f"ADF: τ = {hasil_adf_orig['stat']}, p-value = {hasil_adf_orig['pvalue']} → d = {d_opt}",
        fontsize=14, fontweight="bold", color="#1F4E79", y=1.01
    )
    fig1.savefig(OUTPUT_PLOT1, dpi=150, bbox_inches="tight", facecolor="#F8F9FA")
    plt.close(fig1)
    print(f"   ✓ Plot 1 disimpan: {OUTPUT_PLOT1}")

    fig2 = plt.figure(figsize=(16, 14))
    fig2.patch.set_facecolor("#F8F9FA")
    gs2  = gridspec.GridSpec(3, 2, figure=fig2, hspace=0.45, wspace=0.32)

    ax2a = fig2.add_subplot(gs2[0, :])
    ax2a.plot(tanggal, y, color=WARNA_ACTUAL, linewidth=1.6, label="Aktual Mingguan", alpha=0.9, zorder=3)
    ax2a.plot(tanggal, y_fit, color=WARNA_PRED, linewidth=1.4, linestyle="--",
              label=f"Prediksi ARIMA({p_opt},{d_opt},{q_opt})", alpha=0.9, zorder=4)
    ax2a.fill_between(tanggal, y, y_fit, where=~np.isnan(y_fit),
                      alpha=0.12, color="gray", label="Area Residual")
    ax2a.axvline(tanggal[n_train], color="black", linewidth=1.2, linestyle=":", label="Batas Train/Test")

    idx_max = np.argmax(y)
    ax2a.annotate(f"Puncak: {int(y[idx_max])} kasus\n({tanggal[idx_max].strftime('%d %b %Y')})",
                  xy=(tanggal[idx_max], y[idx_max]),
                  xytext=(tanggal[idx_max] - pd.Timedelta(weeks=12), y[idx_max] * 0.85),
                  arrowprops=dict(arrowstyle="->", color="#555"),
                  fontsize=8.5, bbox=dict(boxstyle="round", fc="white", ec="#1F4E79", alpha=0.8))

    style_ax(ax2a, f"Aktual vs Prediksi ARIMA({p_opt},{d_opt},{q_opt}) — Mingguan",
             ylabel="Jumlah Kasus TB / Minggu")
    ax2a.legend(fontsize=9.5, loc="upper left")

    metrik_txt = (f"Test Set (Out-of-Sample):\nMAE  = {MAE:.2f}\nRMSE = {RMSE:.2f}\n"
                  f"WAPE = {WAPE:.2f}%\nSMAPE= {SMAPE:.2f}%\nR²   = {R2:.4f}")
    ax2a.text(0.99, 0.97, metrik_txt, transform=ax2a.transAxes,
              fontsize=9, va="top", ha="right", family="monospace",
              bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#E74C3C", alpha=0.9))

    ax2b = fig2.add_subplot(gs2[1, 0])
    scatter_mask = ~np.isnan(y_fit)
    ax2b.scatter(y[scatter_mask], y_fit[scatter_mask],
                 alpha=0.55, color=WARNA_PRED, edgecolors="white", s=35, linewidths=0.5)
    lim_min = min(y[scatter_mask].min(), np.nanmin(y_fit)) * 0.9
    lim_max = max(y[scatter_mask].max(), np.nanmax(y_fit)) * 1.05
    ax2b.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.2, label="Ideal (y=x)")
    style_ax(ax2b, "Aktual vs Prediksi (Scatter)", xlabel="Aktual Mingguan", ylabel="Prediksi Mingguan")
    ax2b.set_xlim(lim_min, lim_max)
    ax2b.set_ylim(lim_min, lim_max)
    ax2b.legend(fontsize=8.5)

    ax2c = fig2.add_subplot(gs2[1, 1])
    ax2c.plot(tanggal, y_residual, color=WARNA_RESID, linewidth=1.2, alpha=0.85)
    ax2c.fill_between(tanggal, 0, y_residual, where=~np.isnan(y_residual),
                      alpha=0.2, color=WARNA_RESID)
    ax2c.axhline(0, color="black", linewidth=1.0, linestyle="-")
    sigma_resid = np.nanstd(y_residual)
    ax2c.axhline(+2*sigma_resid, color="red", linewidth=1, linestyle=":", label=f"+2σ ({2*sigma_resid:.1f})")
    ax2c.axhline(-2*sigma_resid, color="red", linewidth=1, linestyle=":", label=f"-2σ ({-2*sigma_resid:.1f})")
    style_ax(ax2c, "Plot Residual ARIMA Mingguan", xlabel="Week_End", ylabel="Residual (kasus)")
    ax2c.legend(fontsize=8)

    ax2d = fig2.add_subplot(gs2[2, 0])
    n_bins = min(25, max(10, len(resid_clean) // 6))
    ax2d.hist(resid_clean, bins=n_bins, color=WARNA_RESID, alpha=0.7, edgecolor="white", density=True)
    x_norm = np.linspace(resid_clean.min(), resid_clean.max(), 200)
    mu_r, s_r = np.mean(resid_clean), np.std(resid_clean)
    ax2d.plot(x_norm, norm.pdf(x_norm, mu_r, s_r), color="red", linewidth=2,
              label=f"Normal (μ={mu_r:.2f}, σ={s_r:.2f})")
    ax2d.axvline(0, color="black", linestyle="--", linewidth=1)
    style_ax(ax2d, "Distribusi Residual", xlabel="Residual", ylabel="Densitas")
    ax2d.legend(fontsize=8.5)

    ax2e = fig2.add_subplot(gs2[2, 1])
    acf_resid = hitung_acf(resid_clean, n_lag_plot)
    ci_r      = 1.96 / np.sqrt(len(resid_clean))
    ax2e.bar(lags[1:], acf_resid[1:], color=WARNA_RESID, alpha=0.7, width=0.7)
    ax2e.axhline(0,    color="black", linewidth=0.8)
    ax2e.axhline( ci_r, color="red", linewidth=1.2, linestyle="--", label=f"±95% CI (±{ci_r:.3f})")
    ax2e.axhline(-ci_r, color="red", linewidth=1.2, linestyle="--")
    style_ax(ax2e, f"ACF Residual ARIMA Mingguan\n(Ljung-Box Q={lb_stat}, p={lb_pval})",
             xlabel="Lag (minggu)", ylabel="Korelasi")
    ax2e.set_xlim(-0.5, n_lag_plot + 0.5)
    ax2e.legend(fontsize=8.5)

    fig2.suptitle(
        f"HASIL MODEL ARIMA({p_opt},{d_opt},{q_opt}) — Kasus TB Mingguan Kab. Bintan\n"
        f"AIC = {model_terbaik['aic']} | BIC = {model_terbaik['bic']} | "
        f"σ² = {model_terbaik['sigma2']} | Test RMSE = {RMSE:.2f} | "
        f"Test R² = {R2:.4f} | Test SMAPE = {SMAPE:.2f}%\n"
        f"arparams = {model_terbaik['arparams']} | maparams = {model_terbaik['maparams']}",
        fontsize=12, fontweight="bold", color="#1F4E79", y=1.02
    )
    fig2.savefig(OUTPUT_PLOT2, dpi=150, bbox_inches="tight", facecolor="#F8F9FA")
    plt.close(fig2)
    print(f"   ✓ Plot 2 disimpan: {OUTPUT_PLOT2}")

    print("\n[7/7] Mengekspor Dataset Mingguan untuk Model Hybrid (GRU & LSTM)...")
    print("─" * 65)

    df_output = df[[
        "Total_TB_Cases",
        "ARIMA_Predicted",
        "Residual",
        "Total_HIV",
        "Total_DM",
        "Population_Density",
    ]].copy()

    n_sebelum = len(df_output)
    df_output = df_output.dropna(subset=["Residual"])
    print(f"   Baris dibuang (awal seri, tanpa fitted): {n_sebelum - len(df_output)}")

    df_output.to_csv(OUTPUT_CSV)
    print(f"   ✓ File CSV disimpan  : {OUTPUT_CSV}")
    print(f"   ✓ Jumlah minggu final: {len(df_output)} minggu")
    print(f"   ✓ Kolom dalam output : {list(df_output.columns)}")

    print("\n" + "█" * 65)
    print("  PIPELINE ARIMA MINGGUAN SELESAI ✓")
    print("█" * 65 + "\n")


if __name__ == "__main__":
    main()
