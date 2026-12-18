import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib

try:
    import tkinter as tk
    from tkinter import filedialog
    HAS_TKINTER = True
except ImportError:
    HAS_TKINTER = False

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR      = os.path.join(BASE_DIR, "Output")
DEFAULT_CSV     = os.path.join(OUTPUT_DIR, "Dataset_Ready_for_Hybrid.csv")
OUT_PLOT_TRAIN  = os.path.join(OUTPUT_DIR, "Plot_3_Training_Loss.png")
OUT_PLOT_EVAL   = os.path.join(OUTPUT_DIR, "Plot_4_Hybrid_Comparison.png")
OUT_PLOT_ERR    = os.path.join(OUTPUT_DIR, "Plot_5_Error_Analysis.png")
OUT_PLOT_DETAIL = os.path.join(OUTPUT_DIR, "Plot_6_Test_Forecast_Detail.png")
OUT_CSV         = os.path.join(OUTPUT_DIR, "Hybrid_Results_Summary.csv")
OUT_METRICS     = os.path.join(OUTPUT_DIR, "Metrics_Summary.csv")

LOOKBACK          = 8       # jendela waktu default: 8 minggu berturut-turut
FEATURES          = ['Residual', 'Total_HIV', 'Total_DM', 'Population_Density']
TARGET_IDX        = 0       # indeks kolom 'Residual' dalam FEATURES
USE_RESIDUAL_ONLY = False   # True: univariate (Residual), False: multivariate
TRAIN_RATIO       = 0.80
VAL_RATIO         = 0.15
H1, H2            = 64, 32
DROPOUT_RATE      = 0.20
EPOCHS            = 200
BATCH_SIZE        = 16
LR                = 0.001
BETA1, BETA2      = 0.9, 0.999
EPS_ADAM          = 1e-8
CLIP_NORM         = 1.0
PATIENCE          = 30
# "mse": 0.5*(yhat-y)^2. "huber": kuadratik di dekat nol, linear di luar delta
# agar lonjakan residual (mis. 484 kasus/minggu) tidak mendominasi gradien.
# Skala target sudah MinMax [0, 1], jadi delta=0.1 = 10% rentang residual.
LOSS_TYPE         = "huber"
HUBER_DELTA       = 0.1

# Auto-tuning terpisah & adil (fair comparison) untuk GRU dan LSTM
AUTO_TUNING     = True
TUNING_EPOCHS   = 80
TUNING_PATIENCE = 20
TUNING_GRID = [
    {"lookback": 4,  "h1": 64,  "h2": 32, "dropout": 0.20, "lr": 0.001},
    {"lookback": 6,  "h1": 64,  "h2": 32, "dropout": 0.20, "lr": 0.001},
    {"lookback": 8,  "h1": 64,  "h2": 32, "dropout": 0.20, "lr": 0.0005},
    {"lookback": 8,  "h1": 96,  "h2": 48, "dropout": 0.15, "lr": 0.0005},
    {"lookback": 8,  "h1": 128, "h2": 64, "dropout": 0.15, "lr": 0.0005},
    {"lookback": 10, "h1": 96,  "h2": 48, "dropout": 0.10, "lr": 0.0005},
    {"lookback": 12, "h1": 64,  "h2": 32, "dropout": 0.20, "lr": 0.0005},
]

C_ACTUAL = "#1A2F5A"
C_ARIMA  = "#7F8C8D"
C_GRU    = "#E74C3C"
C_LSTM   = "#27AE60"
C_TRAIN  = "#2980B9"
C_VAL    = "#E67E22"
C_GRID   = "#EEF2F7"


def pilih_file_csv(default_path: str) -> str:
    if os.environ.get("TB_PIPELINE_AUTO", "").strip().lower() in {"1", "true", "yes", "y"}:
        return default_path
    if HAS_TKINTER:
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            initial = os.path.dirname(default_path) if os.path.exists(os.path.dirname(default_path)) else BASE_DIR
            path = filedialog.askopenfilename(
                initialdir=initial,
                title="Pilih File CSV Hasil ARIMA (Dataset_Ready_for_Hybrid.csv)",
                filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            )
            root.destroy()
            if path:
                return path
        except Exception:
            pass
    return default_path


# ─────────────────────────────────────────────────────────────────────────────
# UTILITAS MATEMATIKA
# ─────────────────────────────────────────────────────────────────────────────

def sigmoid(x):
    pos = x >= 0
    out = np.empty_like(x, dtype=float)
    out[pos]  = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_neg   = np.exp(x[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out

def xavier(r, c):
    lim = np.sqrt(6.0 / (r + c))
    return np.random.uniform(-lim, lim, (r, c))

def he(r, c):
    return np.random.randn(r, c) * np.sqrt(2.0 / c)


# ─────────────────────────────────────────────────────────────────────────────
# MINMAX SCALER & ADAM OPTIMIZER
# ─────────────────────────────────────────────────────────────────────────────

class MinMaxScaler:
    def fit(self, X):
        self.lo  = X.min(axis=0)
        self.hi  = X.max(axis=0)
        self.rng = np.where(self.hi - self.lo == 0, 1.0, self.hi - self.lo)
        return self

    def transform(self, X):
        return (X - self.lo) / self.rng

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inv_target(self, ys):
        return ys * self.rng[TARGET_IDX] + self.lo[TARGET_IDX]


class AdamState:
    def __init__(self, shape):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)

    def step(self, param, grad, t, lr=LR):
        self.m = BETA1 * self.m + (1 - BETA1) * grad
        self.v = BETA2 * self.v + (1 - BETA2) * grad**2
        m_hat  = self.m / (1 - BETA1**t)
        v_hat  = self.v / (1 - BETA2**t)
        param -= lr * m_hat / (np.sqrt(v_hat) + EPS_ADAM)
        return param


# ─────────────────────────────────────────────────────────────────────────────
# GRU LAYER (Manual NumPy + BPTT)
# ─────────────────────────────────────────────────────────────────────────────

class GRULayer:
    PARAM_NAMES = ['Wz', 'bz', 'Wr', 'br', 'Wh', 'bh']

    def __init__(self, in_dim, hid_dim, return_seq=True, dropout_rate=DROPOUT_RATE):
        self.H, self.D = hid_dim, in_dim
        self.ret = return_seq
        self.dropout_rate = dropout_rate
        d = hid_dim + in_dim

        self.Wz = xavier(hid_dim, d);  self.bz = np.zeros(hid_dim)
        self.Wr = xavier(hid_dim, d);  self.br = np.zeros(hid_dim)
        self.Wh = xavier(hid_dim, d);  self.bh = np.zeros(hid_dim)

        self._adam  = {n: AdamState(getattr(self, n).shape) for n in self.PARAM_NAMES}
        self._grads = {n: np.zeros_like(getattr(self, n)) for n in self.PARAM_NAMES}

    def zero_grad(self):
        for n in self.PARAM_NAMES:
            self._grads[n].fill(0.0)

    def forward(self, X, training=False):
        T = X.shape[0]
        h = np.zeros(self.H)
        self._c = []
        hs = []

        for t in range(T):
            xt  = X[t]
            xh  = np.concatenate([h, xt])

            z   = sigmoid(self.Wz @ xh + self.bz)
            r   = sigmoid(self.Wr @ xh + self.br)

            xhr    = np.concatenate([r * h, xt])
            h_til  = np.tanh(self.Wh @ xhr + self.bh)

            h_prev = h.copy()
            h      = (1 - z) * h_prev + z * h_til

            if training and self.dropout_rate > 0:
                mask = (np.random.rand(self.H) >= self.dropout_rate).astype(float)
                mask /= (1.0 - self.dropout_rate + 1e-9)
            else:
                mask = np.ones(self.H)
            h = h * mask

            self._c.append((xt, h_prev, z, r, h_til, xh, xhr, mask))
            hs.append(h.copy())

        return np.array(hs) if self.ret else hs[-1]

    def backward(self, dout_ext, accumulate=False):
        T    = len(self._c)
        H, D = self.H, self.D

        if self.ret:
            dout_t = [dout_ext[t].copy() for t in range(T)]
        else:
            dout_t = [np.zeros(H) for _ in range(T)]
            dout_t[-1] = dout_ext.ravel()[:H]

        dWz = np.zeros_like(self.Wz); dbz = np.zeros_like(self.bz)
        dWr = np.zeros_like(self.Wr); dbr = np.zeros_like(self.br)
        dWh = np.zeros_like(self.Wh); dbh = np.zeros_like(self.bh)

        dh_next = np.zeros(H)
        dX      = np.zeros((T, D))

        for t in reversed(range(T)):
            xt, h_prev, z, r, h_til, xh, xhr, mask = self._c[t]

            dh      = dout_t[t] * mask + dh_next
            dh_til  = dh * z
            dz      = dh * (h_til - h_prev)
            dh_prev = dh * (1 - z)

            dh_pre = dh_til * (1.0 - h_til**2)
            dWh += np.outer(dh_pre, xhr);  dbh += dh_pre
            dxhr = self.Wh.T @ dh_pre

            dr_h     = dxhr[:H]
            dX[t]   += dxhr[H:]
            dr       = dr_h * h_prev
            dh_prev += dr_h * r

            dz_pre = dz * z * (1.0 - z)
            dWz += np.outer(dz_pre, xh);  dbz += dz_pre
            dxhz = self.Wz.T @ dz_pre

            dr_pre = dr * r * (1.0 - r)
            dWr += np.outer(dr_pre, xh);  dbr += dr_pre
            dxhr2 = self.Wr.T @ dr_pre

            dh_prev += dxhz[:H] + dxhr2[:H]
            dX[t]   += dxhz[H:] + dxhr2[H:]

            dh_next = dh_prev

        grads_sample = {'Wz': dWz, 'bz': dbz, 'Wr': dWr, 'br': dbr, 'Wh': dWh, 'bh': dbh}
        if accumulate:
            for n in self.PARAM_NAMES:
                self._grads[n] += grads_sample[n]
        else:
            self._grads = grads_sample
        return dX

    def update(self, t_step, clip_scale=1.0, lr=LR):
        for n in self.PARAM_NAMES:
            g = self._grads[n] * clip_scale
            setattr(self, n, self._adam[n].step(getattr(self, n), g, t_step, lr=lr))


# ─────────────────────────────────────────────────────────────────────────────
# LSTM LAYER (Manual NumPy + BPTT)
# ─────────────────────────────────────────────────────────────────────────────

class LSTMLayer:
    PARAM_NAMES = ['Wf', 'bf', 'Wi', 'bi', 'Wg', 'bg', 'Wo', 'bo']

    def __init__(self, in_dim, hid_dim, return_seq=True, dropout_rate=DROPOUT_RATE):
        self.H, self.D = hid_dim, in_dim
        self.ret = return_seq
        self.dropout_rate = dropout_rate
        d = hid_dim + in_dim

        self.Wf = xavier(hid_dim, d);  self.bf = np.ones(hid_dim)
        self.Wi = xavier(hid_dim, d);  self.bi = np.zeros(hid_dim)
        self.Wg = xavier(hid_dim, d);  self.bg = np.zeros(hid_dim)
        self.Wo = xavier(hid_dim, d);  self.bo = np.zeros(hid_dim)

        self._adam  = {n: AdamState(getattr(self, n).shape) for n in self.PARAM_NAMES}
        self._grads = {n: np.zeros_like(getattr(self, n)) for n in self.PARAM_NAMES}

    def zero_grad(self):
        for n in self.PARAM_NAMES:
            self._grads[n].fill(0.0)

    def forward(self, X, training=False):
        T = X.shape[0]
        h, c = np.zeros(self.H), np.zeros(self.H)
        self._c_cache = []
        hs = []

        for t in range(T):
            xt = X[t]
            xh = np.concatenate([h, xt])

            f = sigmoid(self.Wf @ xh + self.bf)
            i = sigmoid(self.Wi @ xh + self.bi)
            g = np.tanh(self.Wg @ xh + self.bg)
            o = sigmoid(self.Wo @ xh + self.bo)

            c_prev = c.copy()
            c      = f * c_prev + i * g
            tc     = np.tanh(c)
            h_prev = h.copy()
            h      = o * tc

            if training and self.dropout_rate > 0:
                mask = (np.random.rand(self.H) >= self.dropout_rate).astype(float)
                mask /= (1.0 - self.dropout_rate + 1e-9)
            else:
                mask = np.ones(self.H)
            h = h * mask

            self._c_cache.append((xt, h_prev, c_prev, f, i, g, o, tc, xh, mask))
            hs.append(h.copy())

        return np.array(hs) if self.ret else hs[-1]

    def backward(self, dout_ext, accumulate=False):
        T    = len(self._c_cache)
        H, D = self.H, self.D

        if self.ret:
            dout_t = [dout_ext[t].copy() for t in range(T)]
        else:
            dout_t = [np.zeros(H) for _ in range(T)]
            dout_t[-1] = dout_ext.ravel()[:H]

        dWf = np.zeros_like(self.Wf); dbf = np.zeros_like(self.bf)
        dWi = np.zeros_like(self.Wi); dbi = np.zeros_like(self.bi)
        dWg = np.zeros_like(self.Wg); dbg = np.zeros_like(self.bg)
        dWo = np.zeros_like(self.Wo); dbo = np.zeros_like(self.bo)

        dh_next = np.zeros(H)
        dc_next = np.zeros(H)
        dX      = np.zeros((T, D))

        for t in reversed(range(T)):
            xt, h_prev, c_prev, f, i, g, o, tc, xh, mask = self._c_cache[t]

            dh = dout_t[t] * mask + dh_next

            do = dh * tc
            dc = dh * o * (1.0 - tc**2) + dc_next

            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc_next = dc * f

            do_pre = do * o * (1.0 - o)
            df_pre = df * f * (1.0 - f)
            di_pre = di * i * (1.0 - i)
            dg_pre = dg * (1.0 - g**2)

            dWo += np.outer(do_pre, xh);  dbo += do_pre
            dWf += np.outer(df_pre, xh);  dbf += df_pre
            dWi += np.outer(di_pre, xh);  dbi += di_pre
            dWg += np.outer(dg_pre, xh);  dbg += dg_pre

            dxh = (self.Wo.T @ do_pre + self.Wf.T @ df_pre +
                   self.Wi.T @ di_pre + self.Wg.T @ dg_pre)

            dh_next = dxh[:H]
            dX[t]   = dxh[H:]

        grads_sample = {
            'Wf': dWf, 'bf': dbf, 'Wi': dWi, 'bi': dbi,
            'Wg': dWg, 'bg': dbg, 'Wo': dWo, 'bo': dbo
        }
        if accumulate:
            for n in self.PARAM_NAMES:
                self._grads[n] += grads_sample[n]
        else:
            self._grads = grads_sample
        return dX

    def update(self, t_step, clip_scale=1.0, lr=LR):
        for n in self.PARAM_NAMES:
            g = self._grads[n] * clip_scale
            setattr(self, n, self._adam[n].step(getattr(self, n), g, t_step, lr=lr))


# ─────────────────────────────────────────────────────────────────────────────
# DENSE LAYER & MODEL SEKUENSIAL
# ─────────────────────────────────────────────────────────────────────────────

class DenseLayer:
    PARAM_NAMES = ['W', 'b']

    def __init__(self, in_dim, out_dim=1):
        self.W      = he(out_dim, in_dim)
        self.b      = np.zeros(out_dim)
        self._adam  = {n: AdamState(getattr(self, n).shape) for n in self.PARAM_NAMES}
        self._grads = {n: np.zeros_like(getattr(self, n)) for n in self.PARAM_NAMES}

    def zero_grad(self):
        for n in self.PARAM_NAMES:
            self._grads[n].fill(0.0)

    def forward(self, h):
        self._h = h.copy()
        return self.W @ h + self.b

    def backward(self, dout, accumulate=False):
        grads_sample = {'W': np.outer(dout, self._h), 'b': dout.copy()}
        if accumulate:
            for n in self.PARAM_NAMES:
                self._grads[n] += grads_sample[n]
        else:
            self._grads = grads_sample
        return self.W.T @ dout

    def update(self, t_step, clip_scale=1.0, lr=LR):
        for n in self.PARAM_NAMES:
            g = self._grads[n] * clip_scale
            setattr(self, n, self._adam[n].step(getattr(self, n), g, t_step, lr=lr))


class HybridAIModel:
    def __init__(self, rnn1, rnn2, dense, lr=LR, loss_type=LOSS_TYPE, huber_delta=HUBER_DELTA):
        self.rnn1   = rnn1
        self.rnn2   = rnn2
        self.dense  = dense
        self.lr     = lr
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.t_adam = 0
        self.train_loss = []
        self.val_loss   = []

    def predict_one(self, X_seq, training=False):
        h1   = self.rnn1.forward(X_seq, training=training)
        h2   = self.rnn2.forward(h1,    training=training)
        yhat = self.dense.forward(h2)
        return yhat

    def _point_mse(self, yhat, y_true):
        """MSE tercatat (0.5 * err^2) agar kurva loss tetap sebanding antar loss."""
        err = float(np.asarray(yhat).ravel()[0]) - float(y_true)
        return err, 0.5 * err * err

    def _loss_grad(self, err):
        """Gradien dL/d(yhat). MSE: err. Huber: dipotong di ±delta."""
        if self.loss_type == "huber":
            if abs(err) <= self.huber_delta:
                return err
            return self.huber_delta * (1.0 if err > 0.0 else -1.0)
        if self.loss_type != "mse":
            raise ValueError(f"LOSS_TYPE tidak dikenal: {self.loss_type!r} (pakai 'mse' atau 'huber')")
        return err

    def _backward_pass(self, grad_loss, accumulate=True):
        dh2 = self.dense.backward(np.array([grad_loss]), accumulate=accumulate)
        dX2 = self.rnn2.backward(dh2, accumulate=accumulate)
        self.rnn1.backward(dX2, accumulate=accumulate)

    def _gradient_norm(self):
        all_g = []
        for layer in [self.rnn1, self.rnn2, self.dense]:
            for g in layer._grads.values():
                all_g.append(g.ravel())
        return np.linalg.norm(np.concatenate(all_g))

    def _apply_updates(self, clip_scale):
        self.t_adam += 1
        self.rnn1.update(self.t_adam, clip_scale, lr=self.lr)
        self.rnn2.update(self.t_adam, clip_scale, lr=self.lr)
        self.dense.update(self.t_adam, clip_scale, lr=self.lr)

    def train_one_epoch(self, X_win, y_win):
        N   = len(X_win)
        idx = np.random.permutation(N)
        epoch_loss = 0.0
        n_batches  = 0

        for start in range(0, N, BATCH_SIZE):
            batch_idx  = idx[start:start + BATCH_SIZE]
            b_len      = len(batch_idx)
            batch_loss = 0.0

            for layer in [self.rnn1, self.rnn2, self.dense]:
                layer.zero_grad()

            for i in batch_idx:
                yhat = self.predict_one(X_win[i], training=True)
                err, mse = self._point_mse(yhat, y_win[i])
                batch_loss += mse
                self._backward_pass(self._loss_grad(err), accumulate=True)

            for layer in [self.rnn1, self.rnn2, self.dense]:
                for n in layer.PARAM_NAMES:
                    layer._grads[n] /= b_len

            gn = self._gradient_norm()
            cs = CLIP_NORM / max(gn, CLIP_NORM)
            self._apply_updates(cs)

            epoch_loss += batch_loss / b_len
            n_batches  += 1

        return epoch_loss / max(n_batches, 1)

    def evaluate(self, X_win, y_win):
        """Selalu mengembalikan rata-rata MSE, bukan nilai Huber."""
        total = 0.0
        for i in range(len(X_win)):
            yhat = self.predict_one(X_win[i], training=False)
            _, mse = self._point_mse(yhat, y_win[i])
            total += mse
        return total / len(X_win)

    def predict_all(self, X_win):
        return np.array([float(self.predict_one(X_win[i], training=False)[0])
                         for i in range(len(X_win))])


def build_gru_model(in_dim, h1=H1, h2=H2, dropout=DROPOUT_RATE, lr=LR):
    r1 = GRULayer(in_dim, h1, return_seq=True,  dropout_rate=dropout)
    r2 = GRULayer(h1,     h2, return_seq=False, dropout_rate=dropout)
    d  = DenseLayer(h2, 1)
    return HybridAIModel(r1, r2, d, lr=lr, loss_type=LOSS_TYPE, huber_delta=HUBER_DELTA)


def build_lstm_model(in_dim, h1=H1, h2=H2, dropout=DROPOUT_RATE, lr=LR):
    r1 = LSTMLayer(in_dim, h1, return_seq=True,  dropout_rate=dropout)
    r2 = LSTMLayer(h1,     h2, return_seq=False, dropout_rate=dropout)
    d  = DenseLayer(h2, 1)
    return HybridAIModel(r1, r2, d, lr=lr, loss_type=LOSS_TYPE, huber_delta=HUBER_DELTA)


def count_params(model):
    """Jumlah parameter = ukuran semua array bobot pada layer, bukan rumus tetap."""
    weights = [
        getattr(layer, name)
        for layer in (model.rnn1, model.rnn2, model.dense)
        for name in layer.PARAM_NAMES
    ]
    return int(sum(p.size for p in weights))


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP DENGAN EARLY STOPPING
# ─────────────────────────────────────────────────────────────────────────────

def latih(model, nama, X_tr, y_tr, X_val, y_val, epochs=EPOCHS, patience=PATIENCE, verbose=True):
    if verbose:
        print(f"\n  ── Melatih {nama} {'─'*max(4, 48-len(nama))}")
    t0 = time.time()
    best_val   = np.inf
    no_improve = 0

    def get_params(m):
        params = {}
        for tag, layer in [('r1', m.rnn1), ('r2', m.rnn2), ('d', m.dense)]:
            for name in layer.PARAM_NAMES:
                params[f'{tag}.{name}'] = getattr(layer, name).copy()
        return params

    def set_params(m, params):
        for tag, layer in [('r1', m.rnn1), ('r2', m.rnn2), ('d', m.dense)]:
            for name in layer.PARAM_NAMES:
                key = f'{tag}.{name}'
                if key in params:
                    setattr(layer, name, params[key].copy())

    best_params = get_params(model)

    for ep in range(1, epochs + 1):
        tr_loss  = model.train_one_epoch(X_tr, y_tr)
        val_loss = model.evaluate(X_val, y_val)

        model.train_loss.append(tr_loss)
        model.val_loss.append(val_loss)

        if val_loss < best_val - 1e-7:
            best_val    = val_loss
            best_params = get_params(model)
            no_improve  = 0
        else:
            no_improve += 1

        if verbose and (ep % 10 == 0 or ep == 1):
            elapsed = time.time() - t0
            print(f"    Epoch {ep:>3}/{epochs}  "
                  f"train={tr_loss:.5f}  val={val_loss:.5f}  "
                  f"best={best_val:.5f}  [{elapsed:.1f}s]")

        if no_improve >= patience:
            if verbose:
                print(f"    ⏹  Early stop di epoch {ep} (no improve {patience}×)")
            break

    set_params(model, best_params)
    elapsed_total = time.time() - t0
    if verbose:
        print(f"    ✓ Selesai. Best val loss = {best_val:.5f} | Waktu = {elapsed_total:.1f}s")
    return model, elapsed_total


# ─────────────────────────────────────────────────────────────────────────────
# METRIK & VISUALISASI
# ─────────────────────────────────────────────────────────────────────────────

def hitung_metrik(actual, pred, nama, train_sec=None, n_params=None):
    abs_err = np.abs(actual - pred)
    mae     = np.mean(abs_err)
    rmse    = np.sqrt(np.mean((actual - pred)**2))
    wape    = np.sum(abs_err) / (np.sum(np.abs(actual)) + 1e-8) * 100
    smape   = np.mean(2 * abs_err / (np.abs(actual) + np.abs(pred) + 1e-8)) * 100
    ss_tot  = np.sum((actual - np.mean(actual))**2)
    r2      = 1 - np.sum((actual - pred)**2) / (ss_tot + 1e-8)
    out = {
        "Model" : nama,
        "MAE"   : round(float(mae),   4),
        "RMSE"  : round(float(rmse),  4),
        "WAPE"  : round(float(wape),  4),
        "SMAPE" : round(float(smape), 4),
        "R2"    : round(float(r2),    4),
    }
    if train_sec is not None:
        out["Train_Sec"] = round(float(train_sec), 2)
    if n_params is not None:
        out["Params"] = int(n_params)
    return out


FJ = {"fontsize": 12, "fontweight": "bold", "color": "#1A2F5A"}
FL = {"fontsize": 9.5, "color": "#444"}
FT = {"labelsize": 8.5}

def ax_style(ax, title="", xlabel="", ylabel="", loc="best"):
    ax.set_title(title, **FJ, pad=8)
    if xlabel: ax.set_xlabel(xlabel, **FL)
    if ylabel: ax.set_ylabel(ylabel, **FL)
    ax.tick_params(**FT)
    ax.set_facecolor(C_GRID)
    ax.grid(True, color="white", lw=0.9, alpha=0.7)
    for sp in ax.spines.values(): sp.set_color("#CED4DA")
    ax.legend(fontsize=8.5, framealpha=0.92, loc=loc)

def plot_loss(gru_m, lstm_m):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#F5F7FA")
    for ax, m, nm in [(a1, gru_m, "Hybrid ARIMA-GRU"), (a2, lstm_m, "Hybrid ARIMA-LSTM")]:
        ep = range(1, len(m.train_loss)+1)
        ax.plot(ep, m.train_loss, color=C_TRAIN, lw=1.8, label="Training Loss")
        ax.plot(ep, m.val_loss,   color=C_VAL,   lw=1.8, ls="--", label="Validation Loss")
        ax.fill_between(ep, m.train_loss, m.val_loss, alpha=0.08, color="gray")
        bi = int(np.argmin(m.val_loss))
        ax.axvline(bi+1, color="red", lw=1.2, ls=":", alpha=0.7)
        ax.annotate(f"Best ep={bi+1}\nval={m.val_loss[bi]:.5f}",
                    xy=(bi+1, m.val_loss[bi]),
                    xytext=(bi+1 + max(1, len(ep)//7), m.val_loss[bi]*1.4),
                    arrowprops=dict(arrowstyle="->", color="red"), fontsize=8, color="red")
        ax_style(ax, f"Learning Curve — {nm}", "Epoch", "MSE Loss")
    fig.suptitle("Training vs Validation Loss — Hybrid GRU & LSTM (Data Mingguan)",
                 fontsize=13, fontweight="bold", color="#1A2F5A")
    fig.tight_layout(rect=[0,0,1,0.94])
    fig.savefig(OUT_PLOT_TRAIN, dpi=150, bbox_inches="tight", facecolor="#F5F7FA")
    plt.close(fig)
    print(f"   ✓ Plot 3 (Training Loss)     : {OUT_PLOT_TRAIN}")

def plot_comparison(tgl, y_act, y_arima, y_gru, y_lstm, m_ar, m_gr, m_ls):
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("#F5F7FA")
    gs  = gridspec.GridSpec(3, 2, hspace=0.48, wspace=0.30)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(tgl, y_act,   color=C_ACTUAL, lw=2.2, label="Aktual Mingguan", zorder=5)
    ax0.plot(tgl, y_arima, color=C_ARIMA,  lw=1.4, label="ARIMA Baseline", ls=":", alpha=0.85, zorder=3)
    ax0.plot(tgl, y_gru,   color=C_GRU,    lw=1.7, label=f"Hybrid GRU  R²={m_gr['R2']:.3f}", ls="--", zorder=4)
    ax0.plot(tgl, y_lstm,  color=C_LSTM,   lw=1.7, label=f"Hybrid LSTM R²={m_ls['R2']:.3f}", ls="-.", zorder=4)
    ax0.fill_between(tgl, y_act, y_gru, alpha=0.06, color=C_GRU)
    pk = np.argmax(y_act)
    ax0.annotate(f"Puncak: {int(y_act[pk])} kasus\n({pd.Timestamp(tgl[pk]).strftime('%d %b %Y')})",
                 xy=(tgl[pk], y_act[pk]),
                 xytext=(tgl[max(0, pk-4)], y_act[pk]*0.85),
                 arrowprops=dict(arrowstyle="->", color="#555"), fontsize=8.5,
                 bbox=dict(boxstyle="round", fc="white", ec=C_ACTUAL, alpha=0.9))
    tbl = (f"  {'Model':<12} {'MAE':>6}  {'RMSE':>7}  {'WAPE%':>7}  {'SMAPE%':>8}  {'R²':>6}\n"
           f"  {'─'*46}\n"
           f"  {'ARIMA':<12} {m_ar['MAE']:>6.1f}  {m_ar['RMSE']:>7.2f}  {m_ar['WAPE']:>6.1f}%  {m_ar['SMAPE']:>7.1f}%  {m_ar['R2']:>6.3f}\n"
           f"  {'Hybrid GRU':<12} {m_gr['MAE']:>6.1f}  {m_gr['RMSE']:>7.2f}  {m_gr['WAPE']:>6.1f}%  {m_gr['SMAPE']:>7.1f}%  {m_gr['R2']:>6.3f}\n"
           f"  {'Hybrid LSTM':<12} {m_ls['MAE']:>6.1f}  {m_ls['RMSE']:>7.2f}  {m_ls['WAPE']:>6.1f}%  {m_ls['SMAPE']:>7.1f}%  {m_ls['R2']:>6.3f}")
    ax0.text(0.01, 0.97, tbl, transform=ax0.transAxes, fontsize=8,
             va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=C_ACTUAL, alpha=0.93))
    ax_style(ax0, "Perbandingan: Aktual vs ARIMA vs Hybrid GRU vs Hybrid LSTM (Mingguan)",
             ylabel="Jumlah Kasus TB / Minggu", loc="upper right")

    for ax, yp, col, nm, m in [(fig.add_subplot(gs[1,0]), y_gru,  C_GRU,  "GRU",  m_gr),
                                (fig.add_subplot(gs[1,1]), y_lstm, C_LSTM, "LSTM", m_ls)]:
        ax.scatter(y_act, yp, alpha=0.55, color=col, edgecolors="white", s=40, zorder=3)
        lo = min(y_act.min(), yp.min())*0.9; hi = max(y_act.max(), yp.max())*1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal (y=x)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.text(0.05, 0.92, f"R²={m['R2']:.4f}", transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round", fc="lightyellow", ec="orange"))
        ax_style(ax, f"Scatter: Aktual vs Hybrid {nm}", "Aktual Mingguan", "Prediksi Mingguan")

    ax3 = fig.add_subplot(gs[2, :])
    cats = ["ARIMA", "Hybrid GRU", "Hybrid LSTM"]
    cols = [C_ARIMA, C_GRU, C_LSTM]
    x    = np.arange(len(cats)); w = 0.22
    for off, (mn, vals) in zip([-w, 0, w],
            [("MAE",    [m_ar['MAE'],   m_gr['MAE'],   m_ls['MAE']]),
             ("RMSE",   [m_ar['RMSE'],  m_gr['RMSE'],  m_ls['RMSE']]),
             ("SMAPE%", [m_ar['SMAPE'], m_gr['SMAPE'], m_ls['SMAPE']])]):
        bs = ax3.bar(x+off, vals, w, label=mn, color=cols, alpha=0.82, edgecolor="white")
        for b, v in zip(bs, vals):
            ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.4,
                     f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax3.set_xticks(x); ax3.set_xticklabels(cats, fontsize=10)
    ax_style(ax3, "Perbandingan Metrik: MAE | RMSE | SMAPE(%) per Model", ylabel="Nilai")

    fig.suptitle(f"Evaluasi Hybrid ARIMA-GRU & ARIMA-LSTM (Mingguan) — "
                 f"Test: {pd.Timestamp(tgl[0]).strftime('%d %b %Y')} – {pd.Timestamp(tgl[-1]).strftime('%d %b %Y')}",
                 fontsize=13, fontweight="bold", color="#1A2F5A")
    fig.savefig(OUT_PLOT_EVAL, dpi=150, bbox_inches="tight", facecolor="#F5F7FA")
    plt.close(fig)
    print(f"   ✓ Plot 4 (Comparison)        : {OUT_PLOT_EVAL}")

def plot_error_analysis(tgl, y_act, y_gru, y_lstm, m_gr, m_ls, m_ar):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#F5F7FA")
    eg = y_act - y_gru; el = y_act - y_lstm

    ax = axes[0,0]
    ax.plot(tgl, eg, color=C_GRU,  lw=1.4, label="Error GRU",  alpha=0.85)
    ax.plot(tgl, el, color=C_LSTM, lw=1.4, label="Error LSTM", alpha=0.85, ls="--")
    ax.axhline(0, color="black", lw=0.9)
    sg = np.std(eg)
    ax.axhline(+2*sg, color=C_GRU, lw=0.9, ls=":", alpha=0.6, label=f"+2σ_GRU={2*sg:.1f}")
    ax.axhline(-2*sg, color=C_GRU, lw=0.9, ls=":", alpha=0.6)
    ax_style(ax, "Error Prediksi Mingguan Sepanjang Waktu", "Week_End", "Error (kasus)")

    ax = axes[0,1]
    bins = max(8, min(18, len(eg)//3))
    ax.hist(eg, bins=bins, alpha=0.55, color=C_GRU,  label=f"GRU  μ={eg.mean():.1f}", density=True, edgecolor="white")
    ax.hist(el, bins=bins, alpha=0.55, color=C_LSTM, label=f"LSTM μ={el.mean():.1f}", density=True, edgecolor="white")
    ax.axvline(0, color="black", lw=1.2, ls="--")
    ax_style(ax, "Distribusi Error Prediksi", "Error (kasus)", "Densitas")

    ax = axes[1,0]
    ax.scatter(y_act, np.abs(eg), alpha=0.55, color=C_GRU,  s=35, label="GRU",  edgecolors="white")
    ax.scatter(y_act, np.abs(el), alpha=0.55, color=C_LSTM, s=35, label="LSTM", edgecolors="white", marker="^")
    ax.axhline(m_gr['MAE'], color=C_GRU,  lw=1.3, ls="--", label=f"MAE GRU={m_gr['MAE']:.1f}")
    ax.axhline(m_ls['MAE'], color=C_LSTM, lw=1.3, ls="-.", label=f"MAE LSTM={m_ls['MAE']:.1f}")
    ax_style(ax, "|Error| vs Aktual — Cek Heteroskedastisitas", "Aktual Mingguan", "|Error|")

    ax = axes[1,1]
    models = ["ARIMA", "Hybrid\nGRU", "Hybrid\nLSTM"]
    r2s    = [m_ar['R2'], m_gr['R2'], m_ls['R2']]
    cols   = [C_ARIMA, C_GRU, C_LSTM]
    bars   = ax.bar(models, r2s, color=cols, alpha=0.82, edgecolor="white", width=0.4)
    ax.axhline(m_ar['R2'], color=C_ARIMA, lw=1.3, ls=":", alpha=0.7, label="Baseline ARIMA")
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x()+bar.get_width()/2, val + 0.01,
                f"R²={val:.3f}", ha="center", fontsize=9, fontweight="bold")
    for i, v in enumerate(r2s[1:], 1):
        d = v - r2s[0]
        c = "darkgreen" if d >= 0 else "red"
        ax.text(i, v + 0.05, f"{d:+.3f}", ha="center", fontsize=9, color=c, fontweight="bold")
    ax.set_ylim(min(-0.2, min(r2s)-0.15), min(1.15, max(r2s)+0.15))
    ax_style(ax, "Perbandingan R² — ARIMA → Hybrid", "", "R² Score", loc="upper left")

    fig.suptitle("Analisis Error Komprehensif — Hybrid GRU & LSTM (Mingguan)",
                 fontsize=13, fontweight="bold", color="#1A2F5A")
    fig.tight_layout(rect=[0,0,1,0.95])
    fig.savefig(OUT_PLOT_ERR, dpi=150, bbox_inches="tight", facecolor="#F5F7FA")
    plt.close(fig)
    print(f"   ✓ Plot 5 (Error Analysis)    : {OUT_PLOT_ERR}")

def plot_test_detail(tgl, y_act, y_arima, y_gru, y_lstm):
    smape_g = np.mean(2 * np.abs(y_act - y_gru)  / (np.abs(y_act) + np.abs(y_gru)  + 1e-8)) * 100
    smape_l = np.mean(2 * np.abs(y_act - y_lstm) / (np.abs(y_act) + np.abs(y_lstm) + 1e-8)) * 100

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#F5F7FA")
    ax.fill_between(tgl, 0, y_act, alpha=0.07, color=C_ACTUAL)
    ax.plot(tgl, y_act,   color=C_ACTUAL, lw=2.2, label="Aktual Test Set", zorder=5)
    ax.plot(tgl, y_arima, color=C_ARIMA,  lw=1.4, label="ARIMA Baseline", ls=":", alpha=0.8, zorder=3)
    ax.plot(tgl, y_gru,   color=C_GRU,    lw=1.9, label=f"Hybrid GRU  (SMAPE={smape_g:.1f}%)", ls="--", zorder=4)
    ax.plot(tgl, y_lstm,  color=C_LSTM,   lw=1.9, label=f"Hybrid LSTM (SMAPE={smape_l:.1f}%)", ls="-.", zorder=4)
    pk = np.argmax(y_act)
    ax.annotate(f"Puncak Test: {int(y_act[pk])} kasus",
                xy=(tgl[pk], y_act[pk]),
                xytext=(tgl[max(0, pk-3)], y_act[pk]*0.85),
                arrowprops=dict(arrowstyle="->", color="#555"), fontsize=8.5,
                bbox=dict(boxstyle="round", fc="white", ec=C_ACTUAL, alpha=0.9))
    ax_style(ax, "Detail Peramalan Mingguan TB — Periode Test Set",
             "Week_End", "Jumlah Kasus TB / Minggu")
    fig.tight_layout()
    fig.savefig(OUT_PLOT_DETAIL, dpi=150, bbox_inches="tight", facecolor="#F5F7FA")
    plt.close(fig)
    print(f"   ✓ Plot 6 (Test Detail)       : {OUT_PLOT_DETAIL}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "█"*68)
    print("  PIPELINE HYBRID ARIMA-GRU & ARIMA-LSTM — TB KAB. BINTAN (WEEKLY)")
    print("█"*68)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    input_csv = pilih_file_csv(DEFAULT_CSV)
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"File CSV tidak ditemukan: {input_csv}")

    print(f"\n[1/7] Memuat dan menyiapkan data mingguan: {os.path.basename(input_csv)}...")
    df = pd.read_csv(input_csv)
    idx_col = next((c for c in ["Week_End", "Date", "Tanggal"] if c in df.columns), df.columns[0])
    df[idx_col] = pd.to_datetime(df[idx_col], errors="coerce")
    df = df.dropna(subset=[idx_col]).set_index(idx_col).sort_index()

    n       = len(df)
    n_train = int(n * TRAIN_RATIO)

    feature_cols = ['Residual'] if USE_RESIDUAL_ONLY else FEATURES
    X_raw   = df[feature_cols].values.astype(float)
    scaler  = MinMaxScaler()
    X_tr_sc = scaler.fit_transform(X_raw[:n_train])
    X_te_sc = scaler.transform(X_raw[n_train:])

    def make_windows(Xsc, lookback):
        Xs, ys = [], []
        for t in range(lookback, len(Xsc)):
            Xs.append(Xsc[t-lookback:t, :])
            ys.append(Xsc[t, TARGET_IDX])
        return np.array(Xs), np.array(ys)

    def split_train_val_windows(Xw, yw, val_ratio=VAL_RATIO):
        n_val = max(1, int(len(Xw) * val_ratio))
        if len(Xw) - n_val < 1:
            n_val = max(1, len(Xw) // 5)
        return Xw[:-n_val], yw[:-n_val], Xw[-n_val:], yw[-n_val:]

    def tune_architecture(arch_name, builder_fn):
        best_cfg = {"lookback": LOOKBACK, "h1": H1, "h2": H2, "dropout": DROPOUT_RATE, "lr": LR}
        if not AUTO_TUNING:
            return best_cfg

        print(f"\n[1.5/7] Auto-tuning {arch_name} (berdasarkan Validation Loss)...")
        best_val_score = np.inf

        for i, cfg in enumerate(TUNING_GRID, start=1):
            lb = cfg["lookback"]
            Xw_tr, yw_tr = make_windows(X_tr_sc, lb)
            Xw_te, _     = make_windows(X_te_sc, lb)
            if len(Xw_tr) < 15 or len(Xw_te) == 0:
                continue

            Xf, yf, Xv, yv = split_train_val_windows(Xw_tr, yw_tr)
            np.random.seed(42)
            m_cand = builder_fn(Xw_tr.shape[2], cfg["h1"], cfg["h2"], cfg["dropout"], cfg["lr"])
            m_cand, _ = latih(m_cand, f"TUNE-{arch_name}", Xf, yf, Xv, yv,
                              epochs=TUNING_EPOCHS, patience=TUNING_PATIENCE, verbose=False)
            val_mse = min(m_cand.val_loss)
            print(f"   [{i}/{len(TUNING_GRID)}] LB={lb}, H=({cfg['h1']},{cfg['h2']}), "
                  f"drop={cfg['dropout']:.2f}, lr={cfg['lr']} -> Val MSE={val_mse:.6f}")

            if val_mse < best_val_score:
                best_val_score = val_mse
                best_cfg = cfg.copy()

        print(f"   ✓ Best {arch_name} config: {best_cfg} (Val MSE={best_val_score:.6f})")
        return best_cfg

    cfg_gru  = tune_architecture("GRU",  build_gru_model)
    cfg_lstm = tune_architecture("LSTM", build_lstm_model)

    lb_gru  = cfg_gru["lookback"]
    lb_lstm = cfg_lstm["lookback"]
    in_dim  = len(feature_cols)

    X_wtr_g, y_wtr_g = make_windows(X_tr_sc, lb_gru)
    X_wte_g, _       = make_windows(X_te_sc, lb_gru)
    Xf_g, yf_g, Xv_g, yv_g = split_train_val_windows(X_wtr_g, y_wtr_g)

    X_wtr_l, y_wtr_l = make_windows(X_tr_sc, lb_lstm)
    X_wte_l, _       = make_windows(X_te_sc, lb_lstm)
    Xf_l, yf_l, Xv_l, yv_l = split_train_val_windows(X_wtr_l, y_wtr_l)

    print(f"\n   ✓ Total sampel       : {n} minggu")
    print(f"   ✓ Train / Test       : {n_train} / {n - n_train} minggu")
    print(f"   ✓ Mode fitur         : {'Univariate (Residual)' if USE_RESIDUAL_ONLY else 'Multivariate'}")
    print(f"   ✓ Kolom fitur        : {feature_cols}")
    print(f"   ✓ Target residual    : min={scaler.lo[0]:.2f}  max={scaler.lo[0]+scaler.rng[0]:.2f}")

    print("\n[2/7] Membangun arsitektur model final...")
    np.random.seed(42)
    gru_model  = build_gru_model(in_dim,  cfg_gru["h1"],  cfg_gru["h2"],  cfg_gru["dropout"],  cfg_gru["lr"])
    np.random.seed(42)
    lstm_model = build_lstm_model(in_dim, cfg_lstm["h1"], cfg_lstm["h2"], cfg_lstm["dropout"], cfg_lstm["lr"])

    n_gru  = count_params(gru_model)
    n_lstm = count_params(lstm_model)
    print(f"   ✓ Loss pelatihan     : {LOSS_TYPE}" + (f" (delta={HUBER_DELTA})" if LOSS_TYPE == "huber" else ""))
    print(f"   ✓ GRU  params = {n_gru:,}  | Config: {cfg_gru}")
    print(f"   ✓ LSTM params = {n_lstm:,} | Config: {cfg_lstm}")

    print(f"\n[3/7] Training ({EPOCHS} epoch max, early stop patience={PATIENCE})...")
    gru_model,  t_gru  = latih(gru_model,  "HYBRID ARIMA-GRU",  Xf_g, yf_g, Xv_g, yv_g)
    lstm_model, t_lstm = latih(lstm_model, "HYBRID ARIMA-LSTM", Xf_l, yf_l, Xv_l, yv_l)

    print("\n[4/7] Rekonstruksi prediksi Hybrid...")
    pred_sc_gru  = gru_model.predict_all(X_wte_g)
    pred_sc_lstm = lstm_model.predict_all(X_wte_l)

    resid_gru_all  = scaler.inv_target(pred_sc_gru)
    resid_lstm_all = scaler.inv_target(pred_sc_lstm)

    max_lb   = max(lb_gru, lb_lstm)
    offset_g = max_lb - lb_gru
    offset_l = max_lb - lb_lstm
    start_te = n_train + max_lb
    n_eval   = min(len(resid_gru_all) - offset_g, len(resid_lstm_all) - offset_l)

    tgl_te     = df.index[start_te:start_te + n_eval]
    y_te_act   = df['Total_TB_Cases'].values[start_te:start_te + n_eval]
    arima_te   = df['ARIMA_Predicted'].values[start_te:start_te + n_eval]
    resid_gru  = resid_gru_all[offset_g:offset_g + n_eval]
    resid_lstm = resid_lstm_all[offset_l:offset_l + n_eval]

    arima_te_clip = np.maximum(0.0, arima_te)
    hybrid_gru    = np.maximum(0.0, arima_te + resid_gru)
    hybrid_lstm   = np.maximum(0.0, arima_te + resid_lstm)

    print(f"   ✓ Sampel evaluasi    : {n_eval} minggu")
    print(f"   ✓ Periode evaluasi   : {tgl_te[0].date()} → {tgl_te[-1].date()}")

    print("\n[5/7] Evaluasi metrik pada Test Set...")
    m_ar = hitung_metrik(y_te_act, arima_te_clip, "ARIMA Baseline",    train_sec=0.0,    n_params=0)
    m_gr = hitung_metrik(y_te_act, hybrid_gru,    "Hybrid ARIMA-GRU",  train_sec=t_gru,  n_params=n_gru)
    m_ls = hitung_metrik(y_te_act, hybrid_lstm,   "Hybrid ARIMA-LSTM", train_sec=t_lstm, n_params=n_lstm)

    print(f"""
      ╔══════════════════════════════════════════════════════════════════════════════╗
      ║                     HASIL EVALUASI MODEL — TEST SET (MINGGUAN)               ║
      ╠═══════════════════╦══════════╦══════════╦══════════╦══════════╦════════╦═════╣
      ║ Model             ║   MAE    ║   RMSE   ║  WAPE %  ║ SMAPE %  ║   R²   ║ Sec ║
      ╠═══════════════════╬══════════╬══════════╬══════════╬══════════╬════════╬═════╣
      ║ ARIMA Baseline    ║ {m_ar['MAE']:>8.2f} ║ {m_ar['RMSE']:>8.2f} ║ {m_ar['WAPE']:>8.2f} ║ {m_ar['SMAPE']:>8.2f} ║ {m_ar['R2']:>6.3f} ║  -  ║
      ║ Hybrid ARIMA-GRU  ║ {m_gr['MAE']:>8.2f} ║ {m_gr['RMSE']:>8.2f} ║ {m_gr['WAPE']:>8.2f} ║ {m_gr['SMAPE']:>8.2f} ║ {m_gr['R2']:>6.3f} ║ {t_gru:>3.0f} ║
      ║ Hybrid ARIMA-LSTM ║ {m_ls['MAE']:>8.2f} ║ {m_ls['RMSE']:>8.2f} ║ {m_ls['WAPE']:>8.2f} ║ {m_ls['SMAPE']:>8.2f} ║ {m_ls['R2']:>6.3f} ║ {t_lstm:>3.0f} ║
      ╚═══════════════════╩══════════╩══════════╩══════════╩══════════╩════════╩═════╝
    """)

    print("[6/7] Membuat 4 panel visualisasi...")
    plot_loss(gru_model, lstm_model)
    plot_comparison(tgl_te, y_te_act, arima_te_clip, hybrid_gru, hybrid_lstm, m_ar, m_gr, m_ls)
    plot_error_analysis(tgl_te, y_te_act, hybrid_gru, hybrid_lstm, m_gr, m_ls, m_ar)
    plot_test_detail(tgl_te, y_te_act, arima_te_clip, hybrid_gru, hybrid_lstm)

    print("\n[7/7] Mengekspor hasil...")
    df_out = pd.DataFrame({
        "Actual_TB_Cases"    : y_te_act.astype(int),
        "ARIMA_Predicted"    : np.round(arima_te_clip, 3),
        "Hybrid_GRU_Pred"    : np.round(hybrid_gru, 3),
        "Hybrid_LSTM_Pred"   : np.round(hybrid_lstm, 3),
        "Residual_GRU_Pred"  : np.round(resid_gru, 3),
        "Residual_LSTM_Pred" : np.round(resid_lstm, 3),
        "Error_GRU"          : np.round(y_te_act - hybrid_gru, 3),
        "Error_LSTM"         : np.round(y_te_act - hybrid_lstm, 3),
    }, index=tgl_te)
    df_out.index.name = "Week_End"
    df_out.to_csv(OUT_CSV)

    df_met = pd.DataFrame([m_ar, m_gr, m_ls]).set_index("Model")
    df_met.to_csv(OUT_METRICS)

    output_files = [OUT_PLOT_TRAIN, OUT_PLOT_EVAL, OUT_PLOT_ERR, OUT_PLOT_DETAIL, OUT_CSV, OUT_METRICS]
    missing = [p for p in output_files if not os.path.isfile(p) or os.path.getsize(p) == 0]
    if missing:
        raise RuntimeError("Output gagal tersimpan: " + ", ".join(missing))

    print(f"   ✓ Hasil prediksi : {OUT_CSV}  ({len(df_out)} minggu)")
    print(f"   ✓ Metrik ringkas : {OUT_METRICS}")
    for p in output_files:
        print(f"   ✓ Tersimpan ({os.path.getsize(p):,} B) : {os.path.basename(p)}")

    pemenang = "GRU" if m_gr['RMSE'] < m_ls['RMSE'] else "LSTM"
    print(f"""
    {"█"*68}
      PIPELINE HYBRID SELESAI ✓
    {"█"*68}

      RINGKASAN:
        Hybrid ARIMA-GRU   → R²={m_gr['R2']:.4f}  RMSE={m_gr['RMSE']:.2f}  WAPE={m_gr['WAPE']:.2f}%  SMAPE={m_gr['SMAPE']:.2f}%  Waktu={t_gru:.1f}s
        Hybrid ARIMA-LSTM  → R²={m_ls['R2']:.4f}  RMSE={m_ls['RMSE']:.2f}  WAPE={m_ls['WAPE']:.2f}%  SMAPE={m_ls['SMAPE']:.2f}%  Waktu={t_lstm:.1f}s
        Model Terbaik      → ARIMA-{pemenang} 🏆
    """)


if __name__ == "__main__":
    main()
