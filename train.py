"""
Birleşik Multi-Branch Pipeline  —  V3 (KÖKTEN DÜZELTİLMİŞ)
=============================================================
V2'den gelen kök sorunlar ve çözümleri:

[V3-BUG1 → FIX] log1p/PowerTransformer karışıklığı
  SORUN : Ridge, KRR ve Kernel tahminlerinde log1p_inverse eksikti.
          Ridge R²=−16.8, KRR R²=−0.18 bu yüzden.
  ÇÖZÜM : log1p tamamen kaldırıldı. TEK dönüşüm: PowerTransformer
           fit(y_train) → her modelde pt.inverse_transform(pred).
           Kural: "fit yalnızca train üzerinde, transform her yerde aynı pt."

[V3-BUG2 → FIX] Stacking baz model seti kirliydi
  SORUN : KRR ve Kernel OOF tahminleri bozuktu (log1p_inverse eksik),
          meta-learner'ı aşağı çekiyordu → Stacking < RF.
  ÇÖZÜM : Stacking baz modelleri: RF + GB + MLP (3 temiz model).
           KRR ve Kernel OOF çıkarıldı.

[V3-BUG3 → FIX] GB'de sample_weight + PowerTransformer çakışması
  SORUN : GB V1'de R²=0.481 iken V2'de 0.459'a düştü.
          GB'nin loss='squared_error' ile sample_weight tutarsız davranıyor.
  ÇÖZÜM : sample_weight sadece RF'e uygulanıyor.
           GB: PowerTransformer hedef, sample_weight=None.

[V3-BUG4 → FIX] Ablasyon kernel'larında inverse eksikti
  SORUN : Sadece K_P ablasyon R²=−0.40 — kernel için de log1p_inverse
          çağrılmıyordu.
  ÇÖZÜM : Tüm kernel tahminleri pt.inverse_transform ile geri döndürülüyor.

[V3-NEW] Gelişmiş Stacking
  - 3 baz model (RF, GB, MLP) × 5-fold OOF, sızdırmaz
  - Ridge meta-learner (positive=True)
  - Her fold'da bağımsız PowerTransformer (sızdırmaz)
  - Test için final modeller tam train üzerinde yeniden eğitiliyor

[V3-NEW] Temiz görselleştirme pipeline'ı
  - Her modelin residual haritası tek bir fonksiyon
  - Quantile bandı GB Quantile ile (PowerTransformer uyumlu)
  - Stacking katsayı grafiği

GPU: CUDA > MPS > CPU
"""

import numpy as np
import pandas as pd
import os, time, warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from tqdm import tqdm

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, PowerTransformer, LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold, train_test_split
from sklearn.impute import SimpleImputer

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

try:
    from alignn_feature_engineering import (
        build_alignn_feature_matrix,
        ATOM_FEATURE_NAMES,
    )
    ALIGNN_AVAILABLE = True
except ImportError:
    ALIGNN_AVAILABLE = False
    print("  [Uyarı] alignn_feature_engineering.py bulunamadı.")
    print("          Yalnızca ana veri seti özellikleri kullanılacak.")


# ══════════════════════════════════════════════════════════════
# Hiperparametreler
# ══════════════════════════════════════════════════════════════

HP = {
    # [V3] K_E hâlâ kapalı (R²=−10 ölçüldü)
    "alpha"   : 0.15,
    "beta"    : 0.70,
    "gamma"   : 0.00,
    "gamma_s" : 0.10,
    "gamma_p" : 0.50,

    "ridge_a" : 0.50,
    "n_pca"   : 24,

    "w_atom"  : 0.40,
    "w_bond"  : 0.35,
    "w_angle" : 0.25,

    "ridge_faz3"      : 1.0,

    "gb_n_estimators" : 200,
    "gb_max_depth"    : 5,
    "gb_lr"           : 0.05,
    "gb_subsample"    : 0.8,

    # MLP
    "mlp_epochs"      : 300,
    "mlp_batch"       : 128,
    "mlp_lr"          : 1e-3,
    "mlp_weight_decay": 1e-4,
    "mlp_dropout1"    : 0.30,
    "mlp_dropout2"    : 0.20,
    "mlp_patience"    : 25,
    "mlp_lr_patience" : 10,
    "mlp_lr_factor"   : 0.5,
    "mlp_grad_clip"   : 1.0,

    # [V3] sample_weight sadece RF için
    "sw_threshold"    : 20.0,
    "sw_multiplier"   : 3.0,

    # Stacking
    "stack_cv_folds"  : 5,
    "stack_ridge_a"   : 0.5,

    # Quantile GB
    "qgb_n_estimators": 200,
    "qgb_max_depth"   : 4,
    "qgb_lr"          : 0.05,
}


# ══════════════════════════════════════════════════════════════
# GPU
# ══════════════════════════════════════════════════════════════

DEVICE  = None
USE_AMP = False

def setup_device():
    global DEVICE, USE_AMP
    if torch.cuda.is_available():
        DEVICE  = torch.device("cuda")
        USE_AMP = True
        print(f"  🟢 GPU  : {torch.cuda.get_device_name(0)}")
        print(f"  🟢 VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
        print("  🟡 GPU  : Apple MPS")
    else:
        DEVICE = torch.device("cpu")
        print("  🔴 CPU fallback")

def to_gpu(arr, dtype=torch.float32):
    return torch.tensor(np.asarray(arr, dtype=np.float32), dtype=dtype, device=DEVICE)

def to_cpu(t):
    return t.detach().cpu().numpy()

def _amp_ctx():
    if USE_AMP and DEVICE.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cpu", enabled=False)

def flush_gpu():
    if DEVICE is not None and DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════
# [V3-FIX1] TEK DÖNÜŞÜM YÖNETİCİSİ
# ══════════════════════════════════════════════════════════════

class TargetTransformer:
    """
    PowerTransformer'ı sarmalar.
    Kural: fit sadece train, transform+inverse her yerde aynı nesne.
    log1p tamamen kaldırıldı.
    """
    def __init__(self):
        self.pt = PowerTransformer(method='yeo-johnson')
        self._fitted = False

    def fit(self, y: np.ndarray) -> 'TargetTransformer':
        self.pt.fit(y.reshape(-1, 1))
        self._fitted = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        assert self._fitted, "fit() çağrılmadı"
        return self.pt.transform(y.reshape(-1, 1)).ravel().astype(np.float32)

    def inverse(self, y_tf: np.ndarray) -> np.ndarray:
        assert self._fitted, "fit() çağrılmadı"
        return np.clip(
            self.pt.inverse_transform(y_tf.reshape(-1, 1)).ravel(),
            0, None).astype(np.float32)

    def clone_fitted(self) -> 'TargetTransformer':
        """Aynı parametrelerle yeni bir nesne döndür (fold başına kopyalama için)."""
        import copy
        return copy.deepcopy(self)


# Global dönüştürücü — main() içinde fit edilir
TT = TargetTransformer()


# ══════════════════════════════════════════════════════════════
# Sample Weight — sadece RF için
# ══════════════════════════════════════════════════════════════

def compute_sample_weights(y: np.ndarray) -> np.ndarray:
    w = np.ones(len(y), dtype=np.float64)
    mask = y > HP["sw_threshold"]
    w[mask] = HP["sw_multiplier"]
    print(f"  [sw] PCE>{HP['sw_threshold']:.0f} → {mask.sum()} örnek × {HP['sw_multiplier']:.0f}×")
    return w


# ══════════════════════════════════════════════════════════════
# GPU Kernel
# ══════════════════════════════════════════════════════════════

def rbf_kernel_gpu(X1_g, X2_g, gamma, batch_size=2048):
    N1 = X1_g.shape[0]
    N2 = X2_g.shape[0]
    K  = torch.zeros(N1, N2, dtype=torch.float32, device=DEVICE)
    for i in range(0, N1, batch_size):
        x1b = X1_g[i:i + batch_size].float()
        X2f = X2_g.float()
        with _amp_ctx():
            dot = x1b @ X2f.T
        dot = dot.float()
        d1  = (x1b ** 2).sum(dim=1, keepdim=True)
        d2  = (X2f  ** 2).sum(dim=1, keepdim=True).T
        sq  = (d1 + d2 - 2.0 * dot).clamp(min=0.0)
        K[i:i + batch_size] = torch.exp(-gamma * sq)
    return K

def normalize_k(K):
    return K / (K.max() + 1e-8)

def build_alignn_kernel(X1, X2, gamma,
                        w_atom=0.4, w_bond=0.35, w_angle=0.25,
                        n_atom=14, n_bond=None):
    X1_g = to_gpu(X1); X2_g = to_gpu(X2)
    total = X1.shape[1]
    if n_bond is None: n_bond = n_atom * 4
    n_bond  = min(n_bond, total - n_atom)
    n_angle = max(0, total - n_atom - n_bond)

    Ka = normalize_k(rbf_kernel_gpu(X1_g[:, :n_atom], X2_g[:, :n_atom], gamma))
    Kb = normalize_k(rbf_kernel_gpu(X1_g[:, n_atom:n_atom+n_bond],
                                     X2_g[:, n_atom:n_atom+n_bond], gamma * 0.5))
    Kc = normalize_k(rbf_kernel_gpu(X1_g[:, n_atom+n_bond:],
                                     X2_g[:, n_atom+n_bond:], gamma * 0.3)) \
         if n_angle > 0 else Ka.clone()

    K_S = w_atom * Ka + w_bond * Kb + w_angle * Kc
    res = to_cpu(K_S)
    del X1_g, X2_g, Ka, Kb, Kc, K_S; flush_gpu()
    return res

def build_process_kernel(X1, X2, gamma):
    X1_g = to_gpu(X1); X2_g = to_gpu(X2)
    K    = normalize_k(rbf_kernel_gpu(X1_g, X2_g, gamma))
    res  = to_cpu(K)
    del X1_g, X2_g, K; flush_gpu()
    return res

def build_fused_kernel(X1a, X2a, X1p, X2p,
                       alpha, beta,
                       gamma_s, gamma_p,
                       w_atom=0.4, w_bond=0.35, w_angle=0.25,
                       n_atom=14, n_bond=None):
    t0  = time.time()
    K_S = build_alignn_kernel(X1a, X2a, gamma_s, w_atom, w_bond, w_angle, n_atom, n_bond)
    K_P = build_process_kernel(X1p, X2p, gamma_p)
    total = alpha + beta
    if total < 1e-8: total = 1.0
    K = (alpha / total) * K_S + (beta / total) * K_P
    return K, time.time() - t0

def kernel_ridge_predict(K_train, K_test, y_train, ridge_alpha=1.0):
    """
    [V3-FIX1] Bu fonksiyon dönüştürülmüş y alır, dönüştürülmüş tahmin döndürür.
    Inverse transform çağıran yer ana koda taşındı.
    """
    K_tr = to_gpu(K_train); y_tr = to_gpu(y_train)
    n    = K_tr.shape[0]
    A    = K_tr + ridge_alpha * torch.eye(n, device=DEVICE)
    av   = torch.linalg.solve(A, y_tr)
    K_te = to_gpu(K_test)
    pred = K_te @ av
    res  = to_cpu(pred)
    del K_tr, K_te, A, av, pred, y_tr; flush_gpu()
    return res


# ══════════════════════════════════════════════════════════════
# MLP
# ══════════════════════════════════════════════════════════════

class MLPRegressor(nn.Module):
    def __init__(self, in_dim, dropout1=0.30, dropout2=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout1),
            nn.Linear(256, 128),   nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout1),
            nn.Linear(128, 64),    nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(dropout2),
            nn.Linear(64, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_train, y_train_tf, X_val, y_val_tf,
              tag="MLP", verbose=False, max_epochs=None):
    """
    [V3-FIX1] y_train_tf ve y_val_tf zaten dönüştürülmüş (TT.transform ile).
    Bu fonksiyon içinde inverse yok.
    """
    epochs = max_epochs or HP["mlp_epochs"]
    model  = MLPRegressor(X_train.shape[1],
                          HP["mlp_dropout1"],
                          HP["mlp_dropout2"]).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(),
                             lr=HP["mlp_lr"],
                             weight_decay=HP["mlp_weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=HP["mlp_lr_patience"],
        factor=HP["mlp_lr_factor"], min_lr=1e-6)
    criterion = nn.MSELoss()

    X_tr_t = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    y_tr_t = torch.tensor(y_train_tf, dtype=torch.float32, device=DEVICE)
    X_va_t = torch.tensor(X_val,   dtype=torch.float32, device=DEVICE)
    y_va_t = torch.tensor(y_val_tf, dtype=torch.float32, device=DEVICE)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t),
                        batch_size=HP["mlp_batch"], shuffle=True, drop_last=False)

    best_val = float('inf'); best_w = None; patience = 0
    tr_losses, va_losses = [], []

    pbar = tqdm(range(epochs), desc=f"  {tag}", unit="ep",
                leave=False, dynamic_ncols=True)
    for epoch in pbar:
        model.train(); ep = 0.0
        for Xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), HP["mlp_grad_clip"])
            optimizer.step()
            ep += loss.item() * len(Xb)
        ep /= len(X_train); tr_losses.append(ep)

        model.eval()
        with torch.no_grad():
            vl = criterion(model(X_va_t), y_va_t).item()
        va_losses.append(vl); scheduler.step(vl)

        if vl < best_val - 1e-6:
            best_val = vl
            best_w   = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if verbose:
            pbar.set_postfix(tr=f"{ep:.4f}", va=f"{vl:.4f}",
                             lr=f"{optimizer.param_groups[0]['lr']:.2e}")
        if patience >= HP["mlp_patience"]:
            pbar.write(f"  [{tag}] Erken durdurma epoch {epoch+1}")
            break
    pbar.close()
    if best_w: model.load_state_dict(best_w)
    return model, tr_losses, va_losses


def predict_mlp(model, X):
    """Dönüştürülmüş uzayda tahmin — inverse çağıran yer ana kod."""
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X, dtype=torch.float32, device=DEVICE))
    return to_cpu(pred)


# ══════════════════════════════════════════════════════════════
# Veri Özellikleri
# ══════════════════════════════════════════════════════════════

NUMERIC_COLS = [
    "Cell_area_measured",
    "ETL_deposition_substrate_temperature",
    "ETL_deposition_thermal_annealing_temperature",
    "ETL_deposition_thermal_annealing_time",
    "Perovskite_deposition_thermal_annealing_temperature",
    "Perovskite_deposition_thermal_annealing_time",
    "Perovskite_deposition_substrate_temperature",
    "HTL_deposition_substrate_temperature",
    "HTL_deposition_thermal_annealing_temperature",
    "HTL_deposition_thermal_annealing_time",
    "JV_light_intensity",
    "Perovskite_deposition_number_of_deposition_steps",
    "Module_number_of_cells_in_module",
]
CATEGORICAL_COLS = [
    "Cell_architecture", "ETL_stack_sequence", "HTL_stack_sequence",
    "Backcontact_stack_sequence", "Perovskite_deposition_procedure",
    "ETL_deposition_procedure", "HTL_deposition_procedure",
    "Substrate_stack_sequence",
]
BOOL_COLS = [
    "Cell_flexible", "Cell_semitransparent", "Perovskite_single_crystal",
    "Perovskite_dimension_3D", "Perovskite_dimension_2D",
    "Perovskite_composition_inorganic", "Perovskite_composition_leadfree",
    "Perovskite_deposition_quenching_induced_crystallisation",
    "Perovskite_deposition_solvent_annealing", "Encapsulation",
]

def _parse_numeric(val):
    if pd.isna(val): return np.nan
    s = str(val).strip()
    if s.lower() in ("unknown", "nan", "", "nan; nan"): return np.nan
    for sep in [" >> ", ";", ","]:
        if sep in s:
            parts = [float(p.strip()) for p in s.split(sep)
                     if _try_float(p.strip()) is not None]
            return np.mean(parts) if parts else np.nan
    return _try_float(s)

def _try_float(s):
    try: return float(s)
    except: return None

def _parse_bool(val):
    if pd.isna(val): return 0.0
    return 1.0 if str(val).strip().lower() in ("true", "1", "yes") else 0.0

def extract_process_features(df):
    col_names = [c for c in NUMERIC_COLS if c in df.columns]
    col_names += [f"bool_{c}" for c in BOOL_COLS if c in df.columns]
    le_enc = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            le.fit(df[col].fillna("UNKNOWN").astype(str))
            le_enc[col] = le
            col_names.append(f"le_{col}")

    rows = []
    for _, row in df.iterrows():
        feat = [_parse_numeric(row.get(c, np.nan)) for c in NUMERIC_COLS if c in df.columns]
        feat += [_parse_bool(row.get(c, False)) for c in BOOL_COLS if c in df.columns]
        for col in CATEGORICAL_COLS:
            if col not in df.columns: continue
            v = str(row.get(col, "UNKNOWN")).strip()
            if v.lower() in ("nan", "", "unknown"): v = "UNKNOWN"
            try:   feat.append(float(le_enc[col].transform([v])[0]))
            except: feat.append(-1.0)
        rows.append(feat)

    X_raw  = np.array(rows, dtype=np.float32)
    imp    = SimpleImputer(strategy="median")
    return imp.fit_transform(X_raw).astype(np.float32), col_names, imp


def load_and_merge(csv_path, target_col="JV_default_PCE",
                   test_size=0.15, val_size=0.15, random_state=42):
    print(f"\n  CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Ham: {df.shape[0]} × {df.shape[1]}")

    col = "JV_reverse_scan_PCE" if "JV_reverse_scan_PCE" in df.columns else target_col
    if col not in df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: {col}")
    y_raw     = df[col].apply(_parse_numeric).values
    valid     = (~np.isnan(y_raw)) & (y_raw > 0) & (y_raw < 35)
    df_clean  = df[valid].reset_index(drop=True)
    y         = y_raw[valid].astype(np.float32)
    print(f"  Geçerli: {len(y)} / {len(df)}")

    if ALIGNN_AVAILABLE:
        X_al, al_names = build_alignn_feature_matrix(df_clean)
        print(f"  ALIGNN: {X_al.shape}")
    else:
        X_al   = np.zeros((len(df_clean), 1), dtype=np.float32)
        al_names = ["alignn_placeholder"]

    X_pr, pr_names, _ = extract_process_features(df_clean)
    print(f"  Proses: {X_pr.shape}")
    X_mg  = np.hstack([X_al, X_pr]).astype(np.float32)

    idx = np.arange(len(y))
    idx_tr, idx_tmp = train_test_split(idx, test_size=test_size+val_size,
                                       random_state=random_state)
    vf = val_size / (test_size + val_size)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=1-vf,
                                      random_state=random_state)

    splits = {
        "train": {"X_alignn": X_al[idx_tr], "X_process": X_pr[idx_tr],
                  "X_merged": X_mg[idx_tr], "y": y[idx_tr]},
        "val"  : {"X_alignn": X_al[idx_va], "X_process": X_pr[idx_va],
                  "X_merged": X_mg[idx_va], "y": y[idx_va]},
        "test" : {"X_alignn": X_al[idx_te], "X_process": X_pr[idx_te],
                  "X_merged": X_mg[idx_te], "y": y[idx_te]},
    }
    meta = {"n_alignn": len(al_names), "n_process": len(pr_names),
            "alignn_names": al_names, "process_names": pr_names}
    print(f"  Bölme → TR:{len(idx_tr)} VA:{len(idx_va)} TE:{len(idx_te)}")
    return splits, meta


# ══════════════════════════════════════════════════════════════
# Değerlendirme
# ══════════════════════════════════════════════════════════════

def evaluate(y_true, y_pred, name="", elapsed=None):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    ts   = f" | ⏱ {elapsed:.1f}s" if elapsed else ""
    print(f"  [{name}]  MAE:{mae:.3f}  RMSE:{rmse:.3f}  R²:{r2:.3f}{ts}")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2}


# ══════════════════════════════════════════════════════════════
# Görselleştirme
# ══════════════════════════════════════════════════════════════

def plot_residual_map(y_true, y_pred, name, save_path):
    si  = np.argsort(y_true)
    ys  = y_true[si]; res = y_pred[si] - ys; xi = np.arange(len(ys))
    norm = mcolors.TwoSlopeNorm(vmin=res.min(), vcenter=0, vmax=res.max())
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    sc = axes[0].scatter(xi, res, c=res, cmap="RdBu_r", norm=norm, s=4, alpha=0.5)
    axes[0].axhline(0, color="k", lw=0.8, ls="--")
    axes[0].set_xlabel("Örnek indeksi (sıralı)"); axes[0].set_ylabel("Residual (%)")
    axes[0].set_title(f"Residual haritası — {name}")
    plt.colorbar(sc, ax=axes[0])

    sc2 = axes[1].scatter(ys, res, c=res, cmap="RdBu_r", norm=norm, s=4, alpha=0.5)
    axes[1].axhline(0, color="k", lw=0.8, ls="--")
    w = max(50, len(ys) // 30)
    ma = np.convolve(np.pad(res, w//2, mode='edge'),
                     np.ones(w)/w, mode='valid')[:len(res)]
    axes[1].plot(ys, ma, "k-", lw=1.5, label=f"Hareketli ort. (w={w})")
    axes[1].legend(fontsize=8)
    axes[1].set_xlabel("Gerçek PCE (%)"); axes[1].set_ylabel("Residual")
    axes[1].set_title(f"Residual vs PCE — {name}")
    plt.colorbar(sc2, ax=axes[1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  ✅ {save_path}")


def plot_quantile_band(y_true, q10, q50, q90, save_path):
    si = np.argsort(y_true)
    ys = y_true[si]
    cov = np.mean((ys >= q10[si]) & (ys <= q90[si])) * 100
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.fill_between(range(len(ys)), q10[si], q90[si], alpha=0.25,
                    color="#1565C0", label=f"q10–q90 (kapsam {cov:.1f}%)")
    ax.plot(q50[si], "--", color="#1565C0", lw=1.2,
            label=f"q50 median (MAE {mean_absolute_error(ys, q50[si]):.3f})")
    ax.plot(ys, "-", color="#E65100", lw=1.5, label="Gerçek PCE")
    ax.set_xlabel("Örnek (sıralı)"); ax.set_ylabel("PCE (%)")
    ax.set_title("Quantile güven bandı — GB Quantile"); ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  ✅ {save_path}")


def plot_stacking_coef(coef, names, save_path):
    si = np.argsort(np.abs(coef))[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 0.6)))
    cols = ["#1565C0" if c >= 0 else "#E65100" for c in coef[si]]
    bars = ax.barh([names[i] for i in si], coef[si], color=cols)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Meta-learner katsayısı")
    ax.set_title("Stacking baz model ağırlıkları")
    for bar, c in zip(bars, coef[si]):
        ax.text(c + (0.002 if c >= 0 else -0.002),
                bar.get_y() + bar.get_height()/2,
                f"{c:.3f}", va="center",
                ha="left" if c >= 0 else "right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  ✅ {save_path}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 72)
    print("  PEROVSKITE PCE PIPELINE  V3 — KÖKTEN DÜZELTİLMİŞ")
    print("  [V3-FIX1] log1p kaldırıldı → tek PowerTransformer her yerde")
    print("  [V3-FIX2] Stacking: RF+GB+MLP (3 temiz baz model)")
    print("  [V3-FIX3] sample_weight sadece RF'e")
    print("  [V3-FIX4] Kernel inverse her ablasyon satırında")
    print("=" * 72)

    print("\n[GPU]")
    setup_device()

    candidates = ["data.csv", "perovskite_data.csv", "dataset.csv",
                  "perovskite.csv", "raw_data.csv"]
    csv_path = next((p for p in candidates if os.path.exists(p)), None)
    if csv_path is None:
        print("\n  [Demo] CSV yok → sentetik")
        csv_path = _create_demo_csv()

    splits, meta = load_and_merge(csv_path)
    y_train = splits["train"]["y"]
    y_val   = splits["val"]["y"]
    y_test  = splits["test"]["y"]

    # ── [V3-FIX1] TEK dönüştürücü — sadece y_train üzerinde fit ──
    TT.fit(y_train)
    y_tr_tf = TT.transform(y_train)   # dönüştürülmüş train hedefi
    y_va_tf = TT.transform(y_val)     # dönüştürülmüş val hedefi

    # ── Özellik ölçekleme ──────────────────────────────────────
    sc_a = StandardScaler(); sc_p = StandardScaler()

    Xa_tr = sc_a.fit_transform(splits["train"]["X_alignn"]).astype(np.float32)
    Xa_va = sc_a.transform(splits["val"]["X_alignn"]).astype(np.float32)
    Xa_te = sc_a.transform(splits["test"]["X_alignn"]).astype(np.float32)

    Xp_tr = sc_p.fit_transform(splits["train"]["X_process"]).astype(np.float32)
    Xp_va = sc_p.transform(splits["val"]["X_process"]).astype(np.float32)
    Xp_te = sc_p.transform(splits["test"]["X_process"]).astype(np.float32)

    Xm_tr = np.hstack([Xa_tr, Xp_tr])
    Xm_va = np.hstack([Xa_va, Xp_va])
    Xm_te = np.hstack([Xa_te, Xp_te])

    # ── [V3-FIX3] sample_weight sadece RF ──────────────────────
    sw_train = compute_sample_weights(y_train)

    # Kernel subsample
    np.random.seed(42)
    n_sub = min(6000, len(Xa_tr))
    idx_k = np.random.choice(len(Xa_tr), n_sub, replace=False)
    Xak = Xa_tr[idx_k]; Xpk = Xp_tr[idx_k]
    yk_tf = y_tr_tf[idx_k]          # [V3-FIX1] TT.transform ile

    n_atom  = 14 if ALIGNN_AVAILABLE else meta["n_alignn"]
    alpha_w = HP["alpha"]; beta_w = HP["beta"]
    w_atom  = HP["w_atom"]; w_bond = HP["w_bond"]; w_angle = HP["w_angle"]

    results = []
    os.makedirs("results", exist_ok=True)

    print(f"\n  n_alignn={meta['n_alignn']}  n_process={meta['n_process']}")
    print(f"  kernel_sub={n_sub}  α={alpha_w}  β={beta_w}  γ=0.00")

    # ══════════════════════════════════════════════════════════
    # FAZ 1 — Birleşik Kernel
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 1 │ K_S+K_P kernel")

    K_tr_b, _ = build_fused_kernel(
        Xak, Xak, Xpk, Xpk, alpha_w, beta_w,
        HP["gamma_s"], HP["gamma_p"], w_atom, w_bond, w_angle, n_atom)
    K_te_b, el = build_fused_kernel(
        Xa_te, Xak, Xp_te, Xpk, alpha_w, beta_w,
        HP["gamma_s"], HP["gamma_p"], w_atom, w_bond, w_angle, n_atom)

    # [V3-FIX1] TT.inverse ile geri döndür
    pred_kernel = TT.inverse(
        kernel_ridge_predict(K_tr_b, K_te_b, yk_tf, HP["ridge_a"]))
    results.append(evaluate(y_test, pred_kernel, "K_S+K_P (V3)", el))

    # ══════════════════════════════════════════════════════════
    # FAZ 2 — Ablasyon  [V3-FIX4: her satırda TT.inverse]
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 2 │ Ablasyon")

    for lbl, aw, bw in tqdm([
        ("Sadece K_S (ALIGNN)",  1.0, 0.0),
        ("Sadece K_P (Proses)",  0.0, 1.0),
        ("K_S+K_P  α=0.15",     0.15, 0.70),
        ("K_S+K_P  α=0.50",     0.50, 0.50),
    ], desc="  Ablasyon"):
        Ktr, _ = build_fused_kernel(
            Xak, Xak, Xpk, Xpk, aw, bw,
            HP["gamma_s"], HP["gamma_p"], w_atom, w_bond, w_angle, n_atom)
        Kte, et = build_fused_kernel(
            Xa_te, Xak, Xp_te, Xpk, aw, bw,
            HP["gamma_s"], HP["gamma_p"], w_atom, w_bond, w_angle, n_atom)
        prd = TT.inverse(kernel_ridge_predict(Ktr, Kte, yk_tf, HP["ridge_a"]))
        results.append(evaluate(y_test, prd, f"Ablasyon │ {lbl}", et))

    # ══════════════════════════════════════════════════════════
    # FAZ 3 — Sklearn baseline (Ridge, RF, MLP) x 3 özellik seti
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 3 │ Ridge / RF+sw / MLP × {ALIGNN, Process, Merged}")

    faz3 = [
        ("ALIGNN only",     Xa_tr, Xa_va, Xa_te),
        ("Process only",    Xp_tr, Xp_va, Xp_te),
        ("Merged (concat)", Xm_tr, Xm_va, Xm_te),
    ]
    y_tr_tf_d = y_tr_tf.astype(np.float64)

    for tag, Xtr, Xva, Xte in tqdm(faz3, desc="  Faz3"):
        # Ridge — [V3-FIX1] TT.inverse
        r = Ridge(alpha=HP["ridge_faz3"])
        r.fit(Xtr, y_tr_tf_d)
        rp = TT.inverse(r.predict(Xte).astype(np.float32))
        results.append(evaluate(y_test, rp, f"Ridge │ {tag}"))

        # RF + sample_weight [V3-FIX3]
        sw = sw_train if "Merged" in tag or "Process" in tag else np.ones(len(y_train))
        rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
        rf.fit(Xtr, y_tr_tf_d, sample_weight=sw)
        rfp = TT.inverse(rf.predict(Xte).astype(np.float32))
        results.append(evaluate(y_test, rfp, f"RF+sw │ {tag}"))

        # MLP
        t0 = time.time()
        m, _, _ = train_mlp(Xtr.astype(np.float32), y_tr_tf,
                             Xva.astype(np.float32), y_va_tf,
                             tag=f"MLP│{tag}")
        mlpp = TT.inverse(predict_mlp(m, Xte.astype(np.float32)))
        results.append(evaluate(y_test, mlpp, f"MLP │ {tag}",
                                elapsed=time.time()-t0))

    # ══════════════════════════════════════════════════════════
    # FAZ 4 — GB (PowerTransformer, sample_weight=None) [V3-FIX3]
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 4 │ GB (PowerTransformer, sample_weight kapalı)")

    batch   = 20; n_total = HP["gb_n_estimators"]
    gb = GradientBoostingRegressor(
        n_estimators=batch, max_depth=HP["gb_max_depth"],
        learning_rate=HP["gb_lr"], subsample=HP["gb_subsample"],
        random_state=42, warm_start=True)

    with tqdm(total=n_total, desc="  GB", unit="ağaç") as pbar:
        trained = 0
        while trained < n_total:
            step = min(batch, n_total - trained); trained += step
            gb.n_estimators = trained
            # [V3-FIX3] sample_weight=None
            gb.fit(Xm_tr, y_tr_tf_d)
            pbar.update(step)

    gb_pred = TT.inverse(gb.predict(Xm_te).astype(np.float32))
    results.append(evaluate(y_test, gb_pred, "GB (merged, no sw)"))

    # RF 200 ağaç (stacking için de kullanılacak)
    print("  RF Merged 200 ağaç + sample_weight...")
    rf_main = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_main.fit(Xm_tr, y_tr_tf_d, sample_weight=sw_train)
    rf_pred = TT.inverse(rf_main.predict(Xm_te).astype(np.float32))
    results.append(evaluate(y_test, rf_pred, "RF+sw Merged (200)"))

    # MLP Merged (Faz4)
    t0 = time.time()
    mlp_mg, _, _ = train_mlp(Xm_tr.astype(np.float32), y_tr_tf,
                              Xm_va.astype(np.float32), y_va_tf,
                              tag="MLP Merged Faz4", verbose=True)
    mlp_mg_pred = TT.inverse(predict_mlp(mlp_mg, Xm_te.astype(np.float32)))
    results.append(evaluate(y_test, mlp_mg_pred, "MLP Merged (Faz4)",
                            elapsed=time.time()-t0))

    # ══════════════════════════════════════════════════════════
    # FAZ 5 — MLP loss eğrileri (3 özellik seti)
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 5 │ MLP loss eğrileri")

    faz5 = [
        ("MLP │ ALIGNN only  (Faz5)", Xa_tr, Xa_va, Xa_te),
        ("MLP │ Process only (Faz5)", Xp_tr, Xp_va, Xp_te),
        ("MLP │ Merged       (Faz5)", Xm_tr, Xm_va, Xm_te),
    ]
    fig_l, axes_l = plt.subplots(1, 3, figsize=(18, 5))
    mlp_f5 = {}
    best_mlp_pred = None

    for ax, (tag, Xtr, Xva, Xte) in zip(axes_l, faz5):
        t0 = time.time()
        m, trl, val = train_mlp(Xtr.astype(np.float32), y_tr_tf,
                                 Xva.astype(np.float32), y_va_tf,
                                 tag=tag, verbose=True)
        p = TT.inverse(predict_mlp(m, Xte.astype(np.float32)))
        res = evaluate(y_test, p, tag, elapsed=time.time()-t0)
        results.append(res); mlp_f5[tag] = m
        if "Merged" in tag: best_mlp_pred = p

        ep = np.arange(1, len(trl)+1)
        ax.plot(ep, trl, label="Train", color="#1565C0", lw=1.5)
        ax.plot(ep, val, label="Val",   color="#E65100", lw=1.5, ls="--")
        ax.axvline(int(np.argmin(val))+1, color="#2E7D32", lw=1, ls=":")
        ax.set_title(tag.split("│")[-1].strip(), fontsize=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (PT uzayı)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle("MLP kayıp eğrileri V3", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/v3_mlp_loss.png", dpi=120, bbox_inches="tight")
    plt.close(); print("  ✅ results/v3_mlp_loss.png")

    # ══════════════════════════════════════════════════════════
    # FAZ 6 — 5-Fold CV (RF + sample_weight)
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 6 │ 5-Fold CV (RF+sw, merged)")

    X_cv = np.vstack([Xm_tr, Xm_va, Xm_te])
    y_cv = np.concatenate([y_train, y_val, y_test])
    sw_cv = compute_sample_weights(y_cv)
    kf   = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_maes, cv_r2s = [], []

    for fi, (tri, vai) in tqdm(enumerate(kf.split(X_cv)),
                                total=5, desc="  5-Fold CV"):
        tt_fold = TargetTransformer().fit(y_cv[tri])
        y_tr_f  = tt_fold.transform(y_cv[tri])
        rf_cv   = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf_cv.fit(X_cv[tri], y_tr_f.astype(np.float64),
                  sample_weight=sw_cv[tri])
        p = tt_fold.inverse(rf_cv.predict(X_cv[vai]).astype(np.float32))
        cv_maes.append(mean_absolute_error(y_cv[vai], p))
        cv_r2s.append(r2_score(y_cv[vai], p))
        tqdm.write(f"  Fold {fi+1}: MAE={cv_maes[-1]:.3f}  R²={cv_r2s[-1]:.3f}")

    print(f"  5-Fold → MAE: {np.mean(cv_maes):.3f}±{np.std(cv_maes):.3f}"
          f"  R²: {np.mean(cv_r2s):.3f}±{np.std(cv_r2s):.3f}")

    # ══════════════════════════════════════════════════════════
    # FAZ 7 — Stacking: RF + GB + MLP [V3-FIX2]
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 7 │ Stacking — 3 baz model (RF+sw, GB, MLP) × 5-fold OOF")

    kf_s = KFold(n_splits=HP["stack_cv_folds"], shuffle=True, random_state=42)
    n_tr = len(Xm_tr)
    oof  = {"RF": np.zeros(n_tr), "GB": np.zeros(n_tr), "MLP": np.zeros(n_tr)}

    for fi, (tri, vai) in enumerate(kf_s.split(Xm_tr)):
        print(f"\n  -- OOF Fold {fi+1}/{HP['stack_cv_folds']} --")
        tt_oof = TargetTransformer().fit(y_train[tri])
        y_tri  = tt_oof.transform(y_train[tri])
        y_vai  = tt_oof.transform(y_train[vai])

        # RF OOF
        rf_oof = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf_oof.fit(Xm_tr[tri], y_tri.astype(np.float64),
                   sample_weight=sw_train[tri])
        oof["RF"][vai] = tt_oof.inverse(
            rf_oof.predict(Xm_tr[vai]).astype(np.float32))

        # GB OOF  [V3-FIX3: sample_weight=None]
        gb_oof = GradientBoostingRegressor(
            n_estimators=HP["gb_n_estimators"],
            max_depth=HP["gb_max_depth"],
            learning_rate=HP["gb_lr"],
            subsample=HP["gb_subsample"], random_state=42)
        gb_oof.fit(Xm_tr[tri], y_tri.astype(np.float64))
        oof["GB"][vai] = tt_oof.inverse(
            gb_oof.predict(Xm_tr[vai]).astype(np.float32))

        # MLP OOF
        m_oof, _, _ = train_mlp(
            Xm_tr[tri].astype(np.float32), y_tri,
            Xm_tr[vai].astype(np.float32), y_vai,
            tag=f"MLP OOF f{fi+1}", max_epochs=150)
        oof["MLP"][vai] = tt_oof.inverse(
            predict_mlp(m_oof, Xm_tr[vai].astype(np.float32)))
        del m_oof

    # Meta-learner fit
    meta_X_tr = np.column_stack(list(oof.values()))
    meta_lr   = Ridge(alpha=HP["stack_ridge_a"], positive=True)
    meta_lr.fit(meta_X_tr, y_train)

    print("\n  Stacking katsayıları:")
    for n, c in zip(oof.keys(), meta_lr.coef_):
        print(f"    {n:6s}: {c:.4f}")
    print(f"  Intercept: {meta_lr.intercept_:.4f}")

    # Final modeller (tam train üzerinde)
    rf_final = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_final.fit(Xm_tr, y_tr_tf_d, sample_weight=sw_train)

    gb_final = GradientBoostingRegressor(
        n_estimators=HP["gb_n_estimators"], max_depth=HP["gb_max_depth"],
        learning_rate=HP["gb_lr"], subsample=HP["gb_subsample"], random_state=42)
    gb_final.fit(Xm_tr, y_tr_tf_d)

    mlp_final, _, _ = train_mlp(Xm_tr.astype(np.float32), y_tr_tf,
                                 Xm_va.astype(np.float32), y_va_tf,
                                 tag="MLP final")

    # Test tahminleri (geri dönüştürülmüş uzay)
    test_rf  = TT.inverse(rf_final.predict(Xm_te).astype(np.float32))
    test_gb  = TT.inverse(gb_final.predict(Xm_te).astype(np.float32))
    test_mlp = TT.inverse(predict_mlp(mlp_final, Xm_te.astype(np.float32)))

    meta_X_te   = np.column_stack([test_rf, test_gb, test_mlp])
    stack_pred  = meta_lr.predict(meta_X_te)
    results.append(evaluate(y_test, stack_pred, "Stacking (RF+GB+MLP, V3)"))

    plot_stacking_coef(meta_lr.coef_, list(oof.keys()),
                       "results/v3_stacking_coef.png")

    # ══════════════════════════════════════════════════════════
    # FAZ 8 — Quantile GB
    # ══════════════════════════════════════════════════════════
    print(f"\n{'─'*72}")
    print("Faz 8 │ Quantile GB (q10/q50/q90)")

    q_preds = {}
    for qv in tqdm([0.1, 0.5, 0.9], desc="  Quantile"):
        qgb = GradientBoostingRegressor(
            loss="quantile", alpha=qv,
            n_estimators=HP["qgb_n_estimators"],
            max_depth=HP["qgb_max_depth"],
            learning_rate=HP["qgb_lr"],
            subsample=0.8, random_state=42)
        qgb.fit(Xm_tr, y_tr_tf_d)
        q_preds[f"q{int(qv*100)}"] = TT.inverse(
            qgb.predict(Xm_te).astype(np.float32))

    plot_quantile_band(y_test, q_preds["q10"], q_preds["q50"],
                       q_preds["q90"], "results/v3_quantile_band.png")
    cov = np.mean((y_test >= q_preds["q10"]) & (y_test <= q_preds["q90"])) * 100
    print(f"  q10-q90 kapsam: {cov:.1f}%  (ideal: ~80%)")

    # ══════════════════════════════════════════════════════════
    # Residual haritaları
    # ══════════════════════════════════════════════════════════
    plot_residual_map(y_test, stack_pred,
                      "Stacking V3", "results/v3_residual_stacking.png")
    plot_residual_map(y_test, rf_pred,
                      "RF+sw Merged", "results/v3_residual_rf.png")

    # ══════════════════════════════════════════════════════════
    # Scatter: RF vs Stacking
    # ══════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    lim = max(y_test.max(), stack_pred.max(), rf_pred.max()) * 1.05
    for ax, pred, ttl, col in [
        (axes[0], rf_pred,    "RF+sw Merged",        "#1565C0"),
        (axes[1], stack_pred, "Stacking RF+GB+MLP V3", "#2E7D32"),
    ]:
        ax.scatter(y_test, pred, s=6, alpha=0.45, c=col)
        ax.plot([0, lim], [0, lim], "r--", lw=1.2)
        r2v  = r2_score(y_test, pred)
        maev = mean_absolute_error(y_test, pred)
        ax.set_title(f"{ttl}\nR²={r2v:.3f}  MAE={maev:.3f}")
        ax.set_xlabel("Gerçek PCE (%)"); ax.set_ylabel("Tahmin PCE (%)")
    plt.suptitle("Gerçek vs Tahmin V3", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/v3_scatter.png", dpi=120, bbox_inches="tight")
    plt.close(); print("  ✅ results/v3_scatter.png")

    # ══════════════════════════════════════════════════════════
    # SONUÇLAR
    # ══════════════════════════════════════════════════════════
    res_df = pd.DataFrame(results)
    res_df.to_csv("results/v3_metrics.csv", index=False)
    rs = res_df.sort_values("R2", ascending=False)

    print(f"\n{'='*72}")
    print("  V3 ÖZET (AZALAN R²)")
    print(f"{'='*72}")
    print(rs.to_string(index=False))

    is_stack = rs["model"].str.contains("Stacking")
    is_mlp   = rs["model"].str.contains("MLP")
    colors   = np.where(is_stack, "#2E7D32",
               np.where(is_mlp, "#E65100", "#1565C0"))

    fig, axes = plt.subplots(1, 2, figsize=(24, max(9, len(rs)*0.35)))
    axes[0].barh(rs["model"], rs["MAE"], color=colors)
    axes[0].set_xlabel("MAE"); axes[0].set_title("Test MAE"); axes[0].invert_xaxis()
    axes[1].barh(rs["model"], rs["R2"],  color=colors)
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_xlabel("R²"); axes[1].set_title("Test R²")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[
        Patch(facecolor="#2E7D32", label="Stacking"),
        Patch(facecolor="#1565C0", label="Kernel/Tree/Linear"),
        Patch(facecolor="#E65100", label="MLP"),
    ], loc="lower right", fontsize=9)
    plt.suptitle("V3 Pipeline — α=0.15 β=0.70 | PowerTransformer | RF+GB+MLP Stacking",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/v3_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()

    if DEVICE is not None and DEVICE.type == "cuda":
        used  = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n  GPU: {used:.2f} / {total:.1f} GB")

    print("\n✅ results/v3_metrics.csv")
    print("✅ results/v3_comparison.png")
    print("✅ results/v3_scatter.png")
    print("✅ results/v3_mlp_loss.png")
    print("✅ results/v3_residual_stacking.png")
    print("✅ results/v3_residual_rf.png")
    print("✅ results/v3_quantile_band.png")
    print("✅ results/v3_stacking_coef.png")
    print(f"\nV3 tamamlandı [{DEVICE}]")


# ══════════════════════════════════════════════════════════════
# Demo CSV
# ══════════════════════════════════════════════════════════════

def _create_demo_csv(n=200, path="data.csv"):
    np.random.seed(0)
    comps = [
        ("MA","1","Pb","1","I","3"), ("FA","1","Pb","1","I","3"),
        ("FA; Cs","0.85; 0.15","Pb","1","I; Br","2.7; 0.3"),
        ("Cs","1","Pb","1","I","3"), ("Cs","1","Sn","1","I","3"),
        ("MA; FA","0.6; 0.4","Pb","1","I","3"),
    ]
    rows = []
    for _ in range(n):
        c = comps[np.random.randint(len(comps))]
        pce = np.clip(np.random.normal(14, 4), 1, 28)
        rows.append({
            "Perovskite_composition_a_ions": c[0],
            "Perovskite_composition_a_ions_coefficients": c[1],
            "Perovskite_composition_b_ions": c[2],
            "Perovskite_composition_b_ions_coefficients": c[3],
            "Perovskite_composition_c_ions": c[4],
            "Perovskite_composition_c_ions_coefficients": c[5],
            "Cell_architecture": np.random.choice(["nip","pin"]),
            "Cell_flexible": "False", "Cell_semitransparent": "False",
            "Cell_area_measured": np.random.uniform(0.04, 1.0),
            "ETL_stack_sequence": np.random.choice(["TiO2-c","SnO2-c","ZnO"]),
            "HTL_stack_sequence": np.random.choice(["Spiro-MeOTAD","PTAA","P3HT"]),
            "Backcontact_stack_sequence": np.random.choice(["Au","Ag"]),
            "Substrate_stack_sequence": np.random.choice(["SLG | FTO","SLG | ITO"]),
            "Perovskite_deposition_procedure": "Spin-coating",
            "ETL_deposition_procedure": np.random.choice(["Spin-coating","ALD"]),
            "HTL_deposition_procedure": "Spin-coating",
            "ETL_deposition_substrate_temperature": np.random.uniform(20, 200),
            "ETL_deposition_thermal_annealing_temperature": np.random.uniform(100, 500),
            "ETL_deposition_thermal_annealing_time": np.random.uniform(10, 120),
            "Perovskite_deposition_thermal_annealing_temperature": np.random.uniform(80, 180),
            "Perovskite_deposition_thermal_annealing_time": np.random.uniform(10, 120),
            "Perovskite_deposition_substrate_temperature": np.random.uniform(20, 80),
            "HTL_deposition_substrate_temperature": "Unknown",
            "HTL_deposition_thermal_annealing_temperature": np.random.uniform(50, 150),
            "HTL_deposition_thermal_annealing_time": np.random.uniform(5, 60),
            "JV_light_intensity": 100.0,
            "JV_reverse_scan_PCE": pce,
            "Perovskite_dimension_3D": "True", "Perovskite_dimension_2D": "False",
            "Perovskite_composition_inorganic":
                "False" if c[0] in ("MA","FA","FA; Cs","MA; FA") else "True",
            "Perovskite_composition_leadfree":
                "True" if c[2] in ("Sn","Bi") else "False",
            "Perovskite_deposition_number_of_deposition_steps": np.random.randint(1,3),
            "Module_number_of_cells_in_module": 0,
            "Perovskite_single_crystal": "False",
            "Perovskite_deposition_quenching_induced_crystallisation": "False",
            "Perovskite_deposition_solvent_annealing": "False",
            "Encapsulation": "False",
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  Demo CSV: {path} ({n} satır)")
    return path


if __name__ == "__main__":
    main()