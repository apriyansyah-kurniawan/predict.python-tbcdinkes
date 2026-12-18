"""
Skrip master pipeline TB Kabupaten Bintan.

Menjalankan berurutan:
  1. preprocess_tb_bintan.main()
  2. aic.main()
  3. arima_tb_pipeline.main()
  4. hybrid_arima_gru_lstm.main()

Setiap tahap dicatat status dan durasinya. Dialog pemilih file dimatikan
(TB_PIPELINE_AUTO=1) supaya pemindaian memakai file di folder project.
preprocess_tb_bintan hanya mengambil register individual dan mengabaikan
laporan agregat TBC.07 / TERDUGA_Januari-Desember.
"""

import os
import sys
import time
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["TB_PIPELINE_AUTO"] = "1"


def _pastikan_interpreter_proyek():
    """Ulangi proses dengan Python .venv bila skrip dipanggil lewat python3 sistem.

    Binary .venv hanya symlink ke Python Homebrew yang sama, jadi perbandingan
    memakai sys.prefix (folder environment), bukan path biner setelah resolve.
    """
    venv_dir = os.path.join(BASE_DIR, ".venv")
    if os.path.realpath(sys.prefix) == os.path.realpath(venv_dir):
        return
    kandidat = [
        os.path.join(venv_dir, "bin", "python"),
        os.path.join(venv_dir, "bin", "python3"),
    ]
    venv_python = next((path for path in kandidat if os.path.isfile(path)), None)
    if venv_python is None:
        return
    os.execv(venv_python, [venv_python, *sys.argv])


def _fmt_durasi(detik: float) -> str:
    if detik < 60:
        return f"{detik:.2f} dtk"
    menit, sisa = divmod(detik, 60)
    if menit < 60:
        return f"{int(menit)} mnt {sisa:.1f} dtk"
    jam, menit = divmod(int(menit), 60)
    return f"{jam} jam {menit} mnt {sisa:.0f} dtk"


def _jalankan_tahap(nama: str, fungsi) -> dict:
    print("\n" + "=" * 68)
    print(f"  MULAI  {nama}")
    print("=" * 68)
    mulai = time.perf_counter()
    status = "OK"
    try:
        fungsi()
    except Exception:
        status = "GAGAL"
        traceback.print_exc()
        raise
    finally:
        durasi = time.perf_counter() - mulai
        print("\n" + "=" * 68)
        print(f"  SELESAI {nama}")
        print(f"  status = {status}   |   waktu = {_fmt_durasi(durasi)}")
        print("=" * 68)
    return {"tahap": nama, "status": status, "detik": durasi}


def _tahap_preprocess():
    import preprocess_tb_bintan
    preprocess_tb_bintan.main()


def _tahap_aic():
    import aic
    aic.main()


def _tahap_arima():
    import arima_tb_pipeline
    arima_tb_pipeline.main()


def _tahap_hybrid():
    import hybrid_arima_gru_lstm
    hybrid_arima_gru_lstm.main()


TAHAPAN = [
    ("1/4  Preprocessing register mingguan", _tahap_preprocess),
    ("2/4  Seleksi orde ARIMA (AIC)", _tahap_aic),
    ("3/4  Pipeline ARIMA mingguan", _tahap_arima),
    ("4/4  Hybrid ARIMA-GRU & ARIMA-LSTM", _tahap_hybrid),
]


def main():
    _pastikan_interpreter_proyek()
    os.chdir(BASE_DIR)
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)

    print("=" * 68)
    print("  RUN PIPELINE - TB KABUPATEN BINTAN")
    print("=" * 68)
    print(f"  Folder kerja : {BASE_DIR}")
    print("  Mode file    : otomatis (tanpa dialog)")
    print("  Filter input : register individual saja; laporan TBC.07 diabaikan")

    ringkasan = []
    mulai_total = time.perf_counter()
    gagal = False

    for nama, fungsi in TAHAPAN:
        mulai_tahap = time.perf_counter()
        try:
            ringkasan.append(_jalankan_tahap(nama, fungsi))
        except Exception:
            if not ringkasan or ringkasan[-1]["tahap"] != nama:
                ringkasan.append({
                    "tahap": nama,
                    "status": "GAGAL",
                    "detik": time.perf_counter() - mulai_tahap,
                })
            gagal = True
            break

    total = time.perf_counter() - mulai_total

    print("\n" + "=" * 68)
    print("  RINGKASAN WAKTU EKSEKUSI")
    print("=" * 68)
    for item in ringkasan:
        print(f"  {item['status']:<6}  {_fmt_durasi(item['detik']):>18}   {item['tahap']}")
    belum = len(TAHAPAN) - len(ringkasan)
    if belum:
        print(f"  {'SKIP':<6}  {'-':>18}   {belum} tahap tidak dijalankan")
    print("-" * 68)
    print(f"  {'TOTAL':<6}  {_fmt_durasi(total):>18}")
    print("=" * 68)

    if gagal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
