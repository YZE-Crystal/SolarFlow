import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import umap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
# Geniş İyon Özellik Tablosu (Faz 2.3)
# [İyon Yarıçapı (Å), Elektronegatiflik (Pauling), Kütle (g/mol), Valans e-]
# ─────────────────────────────────────────
ION_FEATURES = {
    # A-site Katyonları
    'MA':  [2.17, 2.55, 32.06,  1],
    'FA':  [2.53, 2.55, 45.06,  1],
    'Cs':  [1.67, 0.79, 132.9,  1],
    'Rb':  [1.52, 0.82, 85.47,  1],
    'K':   [1.38, 0.82, 39.10,  1],
    'DMA': [2.72, 2.30, 46.07,  1],
    'EA':  [2.74, 2.50, 46.07,  1],
    'GA':  [2.78, 2.55, 60.06,  1],

    # B-site Metal Katyonları
    'Pb':  [1.19, 2.33, 207.2,  2],
    'Sn':  [1.10, 1.96, 118.7,  2],
    'Bi':  [1.03, 2.02, 208.98, 3],
    'Ge':  [0.73, 2.01, 72.63,  2],
    'Ti':  [0.61, 1.54, 47.87,  4],
    'Cu':  [0.73, 1.90, 63.55,  2],
    'Mn':  [0.83, 1.55, 54.94,  2],

    # X/C-site Halojen Anyonları
    'I':   [2.20, 2.66, 126.9,  -1],
    'Br':  [1.96, 2.96, 79.9,   -1],
    'Cl':  [1.81, 3.16, 35.45,  -1],
    'F':   [1.33, 3.98, 19.00,  -1],
    'SCN': [2.17, 2.58, 58.08,  -1],
}

def parse_ion_features(ion_str, coef_str):
    if pd.isna(ion_str):
        return [0.0] * 8
    ions = [i.strip() for i in str(ion_str).split(';')]
    try:
        coefs = [float(c.strip()) for c in str(coef_str).split(';')]
        if len(coefs) != len(ions) or sum(coefs) == 0:
            coefs = [1.0 / len(ions)] * len(ions)
    except:
        coefs = [1.0 / len(ions)] * len(ions)
    total = sum(coefs)
    coefs = [c / total for c in coefs]
    feat_matrix = np.zeros((len(ions), 4))
    for i, (ion, w) in enumerate(zip(ions, coefs)):
        if ion in ION_FEATURES:
            feat_matrix[i] = ION_FEATURES[ion]
    weighted_avg = np.average(feat_matrix, weights=coefs, axis=0)
    if len(ions) > 1:
        weighted_std = np.sqrt(np.average((feat_matrix - weighted_avg)**2, weights=coefs, axis=0))
    else:
        weighted_std = np.zeros(4)
    return weighted_avg.tolist() + weighted_std.tolist()

def compute_lattice_descriptors(r_A, r_B, r_X):
    denom = np.sqrt(2) * (r_B + r_X)
    goldschmidt_t = (r_A + r_X) / denom if denom > 0 else 0.0
    octahedral_mu = r_B / r_X if r_X > 0 else 0.0
    t_deviation   = abs(goldschmidt_t - 0.9)
    a_approx   = 2.0 * (r_B + r_X)
    vol_approx = a_approx ** 3
    return goldschmidt_t, octahedral_mu, t_deviation, a_approx, vol_approx

CUTOFF_RADIUS = 8.0
def compute_neighbor_features(r_B, r_X, cutoff=CUTOFF_RADIUS):
    bx_bond_length = r_B + r_X
    
    # HATA BURADAYDI: bx_bond_length NaN veya 0 ise güvenli değerler döndür
    if np.isnan(bx_bond_length) or bx_bond_length <= 0:
        return 0.0, 0, 0.0, 0.0

    if bx_bond_length <= cutoff:
        n_neighbors = 6
    else:
        n_neighbors = max(0, int(6 * (cutoff / bx_bond_length)))
    
    vol_shell = (4/3) * np.pi * (cutoff**3)
    neighbor_density = n_neighbors / vol_shell if vol_shell > 0 else 0.0
    bond_cutoff_ratio = bx_bond_length / cutoff
    
    return bx_bond_length, n_neighbors, neighbor_density, bond_cutoff_ratio

def extract_features(df):
    features = []
    for _, row in df.iterrows():
        a_feat = parse_ion_features(row.get("Perovskite_composition_a_ions"), row.get("Perovskite_composition_a_ions_coefficients"))
        b_feat = parse_ion_features(row.get("Perovskite_composition_b_ions"), row.get("Perovskite_composition_b_ions_coefficients"))
        c_feat = parse_ion_features(row.get("Perovskite_composition_c_ions"), row.get("Perovskite_composition_c_ions_coefficients"))
        r_A, r_B, r_X = a_feat[0], b_feat[0], c_feat[0]
        en_B, en_X = b_feat[1], c_feat[1]
        try:
            band_gap = float(row.get("Perovskite_band_gap", 1.6))
        except:
            band_gap = 1.6
        if pd.isna(band_gap): band_gap = 1.6
        g_t, mu, t_dev, a_lat, v_lat = compute_lattice_descriptors(r_A, r_B, r_X)
        bx_bond, n_nb, nb_dens, bond_ratio = compute_neighbor_features(r_B, r_X)
        en_diff_BX = abs(en_B - en_X)
        a_std_radius = a_feat[4]
        ionic_char = 1 - np.exp(-0.25 * (en_diff_BX ** 2))
        combined = (a_feat[:4] + b_feat[:4] + c_feat[:4] + [band_gap] + [g_t, mu, t_dev, a_lat, v_lat] + [bx_bond, n_nb, nb_dens, bond_ratio] + [en_diff_BX, a_std_radius, ionic_char])
        features.append(combined)
    feature_names = ["A_radius", "A_electronegativity", "A_mass", "A_valence", "B_radius", "B_electronegativity", "B_mass", "B_valence", "X_radius", "X_electronegativity", "X_mass", "X_valence", "Band_gap", "Goldschmidt_Tolerance", "Octahedral_Factor", "Tolerance_Deviation", "Lattice_Param_a", "Unit_Cell_Volume", "BX_Bond_Length", "Neighbor_Count", "Neighbor_Density", "Bond_Cutoff_Ratio", "EN_Diff_BX", "A_Site_Diversity", "Ionic_Character"]
    return pd.DataFrame(features, columns=feature_names)

def remove_invalid_samples(df, X_feat, target_col="JV_default_PCE", pce_min=0.1, pce_max=35.0):
    y = pd.to_numeric(df[target_col], errors='coerce')
    mask_valid = (y.notna() & (y >= pce_min) & (y <= pce_max) & (X_feat["B_radius"] > 0) & (X_feat["X_radius"] > 0) & X_feat.notna().all(axis=1))
    return df[mask_valid].reset_index(drop=True), X_feat[mask_valid].reset_index(drop=True), y[mask_valid].reset_index(drop=True)

# ─────────────────────────────────────────
# ANA PIPELINE (DÜZENLENMİŞ: PROCESSED DATAYI OKUR)
# ─────────────────────────────────────────
def build_feature_branch():
    print("=" * 60)
    print("Perovskit Özellik Pipeline'ı (Split Veriler Okunuyor)")
    print("=" * 60)

    os.makedirs("features", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    splits_data = {}
    split_names = ["train", "val", "test"]

    for name in split_names:
        path = f"processed_data/{name}.csv"
        print(f"\n[{name.upper()}] verisi yükleniyor: {path}")
        df_split = pd.read_csv(path, low_memory=False)
        
        print(f"   Özellikler çıkarılıyor...")
        X_split = extract_features(df_split).fillna(0.0)
        
        print(f"   Temizlik yapılıyor...")
        df_clean, X_clean, y_clean = remove_invalid_samples(df_split, X_split)
        
        splits_data[name] = (df_clean, X_clean, y_clean)
        print(f"   Tamamlandı: {len(X_clean)} geçerli örnek.")

    # ── Kaydet ──
    print("\n[5/6] Özellikler kaydediliyor...")
    scaler = StandardScaler()
    # Scaler'ı sadece train ile fit ediyoruz
    scaler.fit(splits_data["train"][1])

    for name in split_names:
        df_s, X_s, y_s = splits_data[name]
        X_s.to_csv(f"features/X_{name}_features.csv", index=False)
        np.save(f"features/y_{name}.npy", y_s.values)
        # Temizlenmiş splitleri geri yazıyoruz (opsiyonel ama tutarlılık sağlar)
        df_s.to_csv(f"processed_data/{name}.csv", index=False)

    # ── Görselleştirme: PCA + UMAP ──
    print("\n[6/6] Latent space görselleştiriliyor (PCA + UMAP)...")
    X_train_scaled = scaler.transform(splits_data["train"][1])
    y_train = splits_data["train"][2].values

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train_scaled)
    
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X_train_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sc1 = axes[0].scatter(X_pca[:,0], X_pca[:,1], c=y_train, cmap='plasma', s=4, alpha=0.4)
    plt.colorbar(sc1, ax=axes[0], label='PCE (%)')
    axes[0].set_title(f'PCA – {splits_data["train"][1].shape[1]} özellik\n(var: {pca.explained_variance_ratio_.sum():.2%})')
    axes[0].set_xlabel('PC 1'); axes[0].set_ylabel('PC 2')

    sc2 = axes[1].scatter(X_umap[:,0], X_umap[:,1], c=y_train, cmap='plasma', s=4, alpha=0.4)
    plt.colorbar(sc2, ax=axes[1], label='PCE (%)')
    axes[1].set_title('UMAP – Latent Space\n(n_neighbors=15, cutoff=4.0Å)')
    axes[1].set_xlabel('UMAP 1'); axes[1].set_ylabel('UMAP 2')

    plt.tight_layout()
    plt.savefig('plots/latent_space_visualization.png', dpi=120)
    print("   Görsel kaydedildi: plots/latent_space_visualization.png")
    plt.close()

    print("\n✅ Pipeline tamamlandı.")

if __name__ == "__main__":
    build_feature_branch()