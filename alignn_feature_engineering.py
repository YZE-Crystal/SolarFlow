"""
ALIGNN Özellik Türetme Modülü
==============================
Ham perovskite CSV verisinden (a_ions, b_ions, c_ions, katsayılar)
ALIGNN'in üç seviyesine karşılık gelen özellikler türetir.

CSV'deki ilgili sütunlar:
  Perovskite_composition_a_ions              → örn: "MA" veya "FA; Cs"
  Perovskite_composition_a_ions_coefficients → örn: "1" veya "0.85; 0.15"
  Perovskite_composition_b_ions              → örn: "Pb"
  Perovskite_composition_b_ions_coefficients → örn: "1"
  Perovskite_composition_c_ions              → örn: "I" veya "I; Br"
  Perovskite_composition_c_ions_coefficients → örn: "3" veya "2.7; 0.3"
  Cell_architecture                          → "nip" veya "pin"

Çıktı:
  X_alignn.csv  →  her satır için Atom + Bond + Angle özellikleri
"""

import numpy as np
import pandas as pd
import os

# ══════════════════════════════════════════════════════════════
# İyon Referans Tablosu
# Kaynak: Shannon (1976) iyonik yarıçaplar, Pauling elektronegatifliği
# Organik katyonlar için literatür ortalaması kullanıldı.
# ══════════════════════════════════════════════════════════════

ION_DATA = {
    # A-site katyonlar (Å cinsinden etkin iyonik yarıçap)
    #  isim      : (yarıçap_Å, elektronegatiflik, valans)
    "MA"         : (2.17, 3.05, 1),   # methylammonium (organik, tahmini)
    "FA"         : (2.53, 2.90, 1),   # formamidinium  (organik, tahmini)
    "Cs"         : (1.88, 0.79, 1),   # sezyum
    "Rb"         : (1.72, 0.82, 1),   # rubidyum
    "K"          : (1.64, 0.82, 1),   # potasyum
    "Na"         : (1.39, 0.93, 1),   # sodyum
    "Li"         : (0.92, 0.98, 1),   # lityum
    "Ag"         : (1.29, 1.93, 1),   # gümüş
    "Tl"         : (1.73, 2.04, 1),   # talyum
    "DMA"        : (2.72, 3.10, 1),   # dimethylammonium (organik, tahmini)
    "EA"         : (2.74, 3.20, 1),   # ethylammonium (organik, tahmini)
    "GA"         : (2.78, 3.15, 1),   # guanidinium (organik, tahmini)

    # B-site katyonlar
    "Pb"         : (1.19, 2.33, 2),
    "Sn"         : (1.10, 1.96, 2),
    "Ge"         : (0.73, 2.01, 2),
    "Bi"         : (1.03, 2.02, 3),
    "Sb"         : (0.76, 2.05, 3),
    "In"         : (0.80, 1.78, 3),
    "Ti"         : (0.61, 1.54, 4),
    "Zr"         : (0.72, 1.33, 4),
    "Hf"         : (0.71, 1.30, 4),
    "Mn"         : (0.83, 1.55, 2),
    "Co"         : (0.75, 1.88, 2),
    "Ni"         : (0.69, 1.91, 2),
    "Cu"         : (0.73, 1.90, 2),
    "Fe"         : (0.78, 1.83, 2),
    "Eu"         : (1.17, 1.20, 2),
    "Ag"         : (1.22, 1.93, 1),   # B-site Ag+ (double perovskite)
    "Au"         : (1.37, 2.54, 1),

    # X-site anyonlar
    "I"          : (2.20, 2.66, -1),
    "Br"         : (1.96, 2.96, -1),
    "Cl"         : (1.81, 3.16, -1),
    "F"          : (1.33, 3.98, -1),
    "SCN"        : (2.17, 2.58, -1),  # thiocyanate
    "BF4"        : (2.28, 3.20, -1),
    "PF6"        : (2.45, 3.20, -1),
}

# Varsayılan: bilinmeyen iyonlar için ortalama değerler
DEFAULT_ION = (1.50, 2.20, 1)


# ══════════════════════════════════════════════════════════════
# Yardımcı: Kompozisyon Ayrıştırma
# ══════════════════════════════════════════════════════════════

def parse_ions(ion_str, coeff_str):
    """
    "MA; Cs"  +  "0.85; 0.15"
    → {"MA": 0.85, "Cs": 0.15}

    Birden fazla ayraç formatını tolere eder: "; " "," " >> "
    """
    if pd.isna(ion_str) or str(ion_str).strip() in ("", "Unknown", "nan"):
        return {}

    # Ayraçları normalize et
    for sep in [" >> ", " | ", ";", ","]:
        if sep in str(ion_str):
            ions   = [x.strip() for x in str(ion_str).split(sep)]
            coeffs = [x.strip() for x in str(coeff_str).split(sep)] \
                     if not pd.isna(coeff_str) else ["1"] * len(ions)
            break
    else:
        ions   = [str(ion_str).strip()]
        coeffs = [str(coeff_str).strip() if not pd.isna(coeff_str) else "1"]

    result = {}
    for ion, coeff in zip(ions, coeffs):
        ion = ion.strip()
        try:
            c = float(coeff)
        except Exception:
            c = 1.0
        if ion:
            result[ion] = c
    return result


def weighted_property(ion_dict, prop_idx):
    """
    İyon sözlüğündeki iyonların prop_idx'inci özelliğinin
    katsayı ağırlıklı ortalamasını döndürür.
    """
    total_w = 0.0
    total_v = 0.0
    for ion, w in ion_dict.items():
        props = ION_DATA.get(ion, DEFAULT_ION)
        total_v += props[prop_idx] * w
        total_w += w
    return total_v / total_w if total_w > 0 else DEFAULT_ION[prop_idx]


# ══════════════════════════════════════════════════════════════
# Seviye 1: Atom (Node) Özellikleri
# ══════════════════════════════════════════════════════════════

def compute_atom_features(a_dict, b_dict, x_dict):
    """
    ALIGNN atom seviyesi → kristalografik tanımlayıcılar.

    Goldschmidt Tolerans Faktörü τ:
        τ = (rA + rX) / (√2 · (rB + rX))
        τ ≈ 1     → ideal kubik perovskite
        τ < 0.9  → distorted/orthorhombik
        τ > 1.0  → hexagonal / layered

    Oktahedral Faktör μ:
        μ = rB / rX
        0.41 < μ < 0.73  → kararlı oktahedra

    Tolerans Sapması (|τ - 1|):
        Ne kadar idealden uzak.

    ΔEN (B–X elektronegatiflik farkı):
        Bağ iyonikliğini temsil eder.
        Düşük ΔEN → daha kovalent → daha uzun taşıyıcı ömrü

    Formül Karmaşıklığı:
        Farklı iyon sayısı — mixed halide / alloy karmaşıklığı.
    """
    rA  = weighted_property(a_dict, 0)
    rB  = weighted_property(b_dict, 0)
    rX  = weighted_property(x_dict, 0)
    enA = weighted_property(a_dict, 1)
    enB = weighted_property(b_dict, 1)
    enX = weighted_property(x_dict, 1)

    eps = 1e-6

    goldschmidt   = (rA + rX) / (np.sqrt(2) * (rB + rX) + eps)
    octahedral    = rB / (rX + eps)
    tol_deviation = abs(goldschmidt - 1.0)
    en_diff_bx    = abs(enB - enX)
    en_diff_ax    = abs(enA - enX)

    # Ağırlıklı ortalama valans
    valB = weighted_property(b_dict, 2)
    valX = weighted_property(x_dict, 2)

    # Formül karmaşıklığı (benzersiz iyon sayısı)
    n_ions = len(a_dict) + len(b_dict) + len(x_dict)

    return np.array([
        goldschmidt,
        octahedral,
        tol_deviation,
        en_diff_bx,
        en_diff_ax,
        rA, rB, rX,
        enA, enB, enX,
        valB, abs(valX),
        n_ions,
    ], dtype=np.float32)


ATOM_FEATURE_NAMES = [
    "Goldschmidt_Tolerance",
    "Octahedral_Factor",
    "Tolerance_Deviation",
    "EN_Diff_BX",
    "EN_Diff_AX",
    "rA_weighted",
    "rB_weighted",
    "rX_weighted",
    "EN_A_weighted",
    "EN_B_weighted",
    "EN_X_weighted",
    "valB_weighted",
    "valX_abs_weighted",
    "N_distinct_ions",
]


# ══════════════════════════════════════════════════════════════
# Seviye 2: Bond (Edge) Özellikleri
# ══════════════════════════════════════════════════════════════

def compute_bond_features(atom_feats):
    """
    ALIGNN bond seviyesi tabular adaptasyonu.

    Gerçek kafes: A–X ve B–X bağ uzunlukları, bağ kuvvet sabitleri.
    Tabular adaptasyon: atom özellik vektörünün "komşuyla etkileşimi".

    "Komşu" olarak global ortalamanın yanı sıra
    bilinen referans değerleri de kullanılır:
      - İdeal kubik perovskite referansı (τ=1, μ=0.5)
      - Saf Pb-I referansı (MAPbI3 standartı)

    Bu sayede her örneğin idealden ne kadar saptığı
    çiftli özellik olarak yakalanır.
    """
    # Referans vektörler
    ref_ideal = np.array([
        1.0,   # goldschmidt ideal
        0.54,  # octahedral MAPbI3
        0.0,   # tolerans sapması ideal
        0.27,  # EN_BX için PbI referansı
        0.39,  # EN_AX için MAPbI3 referansı
        2.17, 1.19, 2.20,  # rA, rB, rX MAPbI3
        3.05, 2.33, 2.66,  # enA, enB, enX MAPbI3
        2.0, 1.0,          # valB, valX MAPbI3
        3.0,               # n_ions (saf ABX3)
    ], dtype=np.float32)

    x   = atom_feats
    ref = ref_ideal[:len(x)]

    mean_vec  = (x + ref) / 2.0
    hadamard  = x * ref
    diff_abs  = np.abs(x - ref)
    diff_sq   = (x - ref) ** 2

    return np.concatenate([mean_vec, hadamard, diff_abs, diff_sq])


def bond_feature_names(atom_names):
    names = []
    for prefix in ["bond_mean", "bond_hadamard", "bond_diff", "bond_diffsq"]:
        names += [f"{prefix}_{n}" for n in atom_names]
    return names


# ══════════════════════════════════════════════════════════════
# Seviye 3: Angle (Line-Graph) Özellikleri
# ══════════════════════════════════════════════════════════════

def compute_angle_features(atom_feats):
    """
    ALIGNN angle (line-graph node) seviyesi tabular adaptasyonu.

    Gerçek kafes: B–X–B bağ açıları.
    Perovskite'de bu açı 180° (ideal kubik) ile ~150° (distorted) arasında değişir.
    Açı, Goldschmidt toleransı ve oktahedral faktörden tahmin edilebilir.

    Tabular adaptasyon:
      1) Tüm özellik çiftlerinin çapraz terimi xi·xj   (B–X–B açı tahmini)
      2) cos(xi·xj) ve sin(xi·xj)                      (açısal periyodik bilgi)
      3) Türetilmiş açı tahmini:
           θ_BXB ≈ 180° - k·(1 - τ)   → kafes tilt açısı
           Bu, oktahedral tilt derecesinin doğrudan tahminidir.
    """
    x = atom_feats
    D = len(x)

    # Çiftli çapraz terimler
    cross = []
    for i in range(D):
        for j in range(i + 1, D):
            cross.append(x[i] * x[j])
    cross = np.array(cross, dtype=np.float32)

    cos_cross = np.cos(cross)
    sin_cross = np.sin(cross)

    # Türetilmiş B–X–B açı tahmini (°)
    tau = x[0]      # Goldschmidt
    mu  = x[1]      # Octahedral
    # Deneysel korelasyon: θ_BXB ≈ 180 - 20·(1-τ)  (CsPbX3 serisinden)
    theta_bxb    = 180.0 - 20.0 * max(0, 1.0 - tau)
    theta_rad    = np.deg2rad(theta_bxb)
    cos_theta    = np.cos(theta_rad)
    sin_theta    = np.sin(theta_rad)

    # Oktahedral tilt derecesi tahmini
    tilt_degree  = max(0.0, (1.0 - tau) * 45.0)  # 0-45° aralığı
    # Band gap ile korelasyon: küçük τ → büyük tilt → büyük band gap
    bg_proxy     = 1.4 + 0.8 * (1.0 - tau) + 0.3 * (1.0 - mu)

    extra = np.array([theta_bxb, cos_theta, sin_theta,
                      tilt_degree, bg_proxy], dtype=np.float32)

    return np.concatenate([cross, cos_cross, sin_cross, extra])


def angle_feature_names(atom_names):
    D = len(atom_names)
    cross_names = []
    for i in range(D):
        for j in range(i + 1, D):
            cross_names.append(f"cross_{atom_names[i]}_x_{atom_names[j]}")
    names = (cross_names
             + [f"cos_{n}" for n in cross_names]
             + [f"sin_{n}" for n in cross_names]
             + ["theta_BXB_deg", "cos_theta_BXB", "sin_theta_BXB",
                "tilt_degree_est", "bandgap_proxy"])
    return names


# ══════════════════════════════════════════════════════════════
# Ek Mimari Özellikleri
# ══════════════════════════════════════════════════════════════

def compute_architecture_features(row):
    """
    Cell_architecture (nip/pin), semitransparent, flexible gibi
    yapısal mimari bilgilerini sayısallaştırır.
    """
    arch = str(row.get("Cell_architecture", "")).strip().lower()
    feats = {
        "is_nip"           : 1.0 if arch == "nip"  else 0.0,
        "is_pin"           : 1.0 if arch == "pin"  else 0.0,
        "is_flexible"      : 1.0 if str(row.get("Cell_flexible", "")).strip().lower() == "true" else 0.0,
        "is_semitransparent": 1.0 if str(row.get("Cell_semitransparent", "")).strip().lower() == "true" else 0.0,
        "is_3d_perovskite" : 1.0 if str(row.get("Perovskite_dimension_3D", "")).strip().lower() == "true" else 0.0,
        "is_2d_perovskite" : 1.0 if str(row.get("Perovskite_dimension_2D", "")).strip().lower() == "true" else 0.0,
        "is_inorganic"     : 1.0 if str(row.get("Perovskite_composition_inorganic", "")).strip().lower() == "true" else 0.0,
        "is_leadfree"      : 1.0 if str(row.get("Perovskite_composition_leadfree", "")).strip().lower() == "true" else 0.0,
    }
    return np.array(list(feats.values()), dtype=np.float32), list(feats.keys())


# ══════════════════════════════════════════════════════════════
# Ana İşlev: Tek Satır → ALIGNN Özellik Vektörü
# ══════════════════════════════════════════════════════════════

def extract_alignn_features(row):
    """
    Bir CSV satırından tüm ALIGNN özelliklerini çıkarır.

    Döndürür: (feature_vector, feature_names)
    """
    # 1) İyon sözlüklerini oluştur
    a_dict = parse_ions(row.get("Perovskite_composition_a_ions"),
                        row.get("Perovskite_composition_a_ions_coefficients"))
    b_dict = parse_ions(row.get("Perovskite_composition_b_ions"),
                        row.get("Perovskite_composition_b_ions_coefficients"))
    x_dict = parse_ions(row.get("Perovskite_composition_c_ions"),
                        row.get("Perovskite_composition_c_ions_coefficients"))

    # Tüm bilinmiyorsa varsayılanı kullan (MAPbI3 benzeri)
    if not a_dict: a_dict = {"MA": 1.0}
    if not b_dict: b_dict = {"Pb": 1.0}
    if not x_dict: x_dict = {"I":  3.0}

    # 2) Seviye 1: Atom özellikleri
    atom_feats  = compute_atom_features(a_dict, b_dict, x_dict)
    atom_names  = ATOM_FEATURE_NAMES

    # 3) Seviye 2: Bond özellikleri
    bond_feats  = compute_bond_features(atom_feats)
    bond_names  = bond_feature_names(atom_names)

    # 4) Seviye 3: Angle özellikleri
    angle_feats = compute_angle_features(atom_feats)
    angle_names = angle_feature_names(atom_names)

    # 5) Mimari özellikleri
    arch_feats, arch_names = compute_architecture_features(row)

    # 6) Birleştir
    all_feats = np.concatenate([atom_feats, bond_feats, angle_feats, arch_feats])
    all_names = atom_names + bond_names + angle_names + arch_names

    return all_feats, all_names


# ══════════════════════════════════════════════════════════════
# Toplu İşlem: Tüm Veri Seti
# ══════════════════════════════════════════════════════════════

def build_alignn_feature_matrix(df):
    """
    DataFrame → ALIGNN özellik matrisi (N × F).
    Döndürür: (X numpy, feature_names list)
    """
    rows = []
    names = None
    errors = 0

    for i, (_, row) in enumerate(df.iterrows()):
        try:
            feats, feat_names = extract_alignn_features(row)
            rows.append(feats)
            if names is None:
                names = feat_names
        except Exception as e:
            if errors == 0:
                print(f"  [Uyarı] Satır {i} işlenemedi: {e}")
            errors += 1
            if names is not None:
                rows.append(np.zeros(len(names), dtype=np.float32))

    if errors > 0:
        print(f"  Toplam {errors} satır varsayılan değerle dolduruldu.")

    X = np.stack(rows, axis=0)
    return X, names


# ══════════════════════════════════════════════════════════════
# Çalıştırma ve Test
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  ALIGNN Özellik Türetme Modülü")
    print("  Atom │ Bond │ Angle seviyeleri")
    print("=" * 65)

    # ── Örnek: veri dosyası varsa yükle ───────────────────────
    data_paths = [
        "data.csv",
        "perovskite_data.csv",
        "dataset.csv",
    ]
    df = None
    for path in data_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"\nVeri yüklendi: {path}  ({len(df)} satır)")
            break

    # ── Veri yoksa demo satırı oluştur ────────────────────────
    if df is None:
        print("\n[Demo] Veri dosyası bulunamadı → örnek satır oluşturuluyor")
        demo_rows = [
            {
                "Perovskite_composition_a_ions": "MA",
                "Perovskite_composition_a_ions_coefficients": "1",
                "Perovskite_composition_b_ions": "Pb",
                "Perovskite_composition_b_ions_coefficients": "1",
                "Perovskite_composition_c_ions": "I",
                "Perovskite_composition_c_ions_coefficients": "3",
                "Cell_architecture": "nip",
                "Cell_flexible": "False",
                "Cell_semitransparent": "False",
                "Perovskite_dimension_3D": "True",
                "Perovskite_dimension_2D": "False",
                "Perovskite_composition_inorganic": "False",
                "Perovskite_composition_leadfree": "False",
            },
            {
                "Perovskite_composition_a_ions": "FA; Cs",
                "Perovskite_composition_a_ions_coefficients": "0.85; 0.15",
                "Perovskite_composition_b_ions": "Pb",
                "Perovskite_composition_b_ions_coefficients": "1",
                "Perovskite_composition_c_ions": "I; Br",
                "Perovskite_composition_c_ions_coefficients": "2.7; 0.3",
                "Cell_architecture": "nip",
                "Cell_flexible": "False",
                "Cell_semitransparent": "False",
                "Perovskite_dimension_3D": "True",
                "Perovskite_dimension_2D": "False",
                "Perovskite_composition_inorganic": "False",
                "Perovskite_composition_leadfree": "False",
            },
            {
                "Perovskite_composition_a_ions": "Cs",
                "Perovskite_composition_a_ions_coefficients": "1",
                "Perovskite_composition_b_ions": "Sn",
                "Perovskite_composition_b_ions_coefficients": "1",
                "Perovskite_composition_c_ions": "I",
                "Perovskite_composition_c_ions_coefficients": "3",
                "Cell_architecture": "pin",
                "Cell_flexible": "False",
                "Cell_semitransparent": "False",
                "Perovskite_dimension_3D": "True",
                "Perovskite_dimension_2D": "False",
                "Perovskite_composition_inorganic": "True",
                "Perovskite_composition_leadfree": "True",
            },
        ]
        df = pd.DataFrame(demo_rows)

    # ── Özellik Matrisi Oluştur ────────────────────────────────
    print(f"\nÖzellik türetme başlıyor ({len(df)} satır)...")
    X, feat_names = build_alignn_feature_matrix(df)

    print(f"\n{'─'*65}")
    print(f"  Özellik matrisi boyutu : {X.shape}")
    print(f"  Toplam özellik sayısı  : {len(feat_names)}")

    # Seviye ayrımı
    n_atom  = len(ATOM_FEATURE_NAMES)
    n_bond  = n_atom * 4   # mean, hadamard, diff, diffsq
    n_angle = X.shape[1] - n_atom - n_bond - 8  # kalan
    print(f"\n  Atom  seviyesi : {n_atom} özellik")
    print(f"  Bond  seviyesi : {n_bond} özellik")
    print(f"  Angle seviyesi : {n_angle} özellik (çapraz terimler + türetilmiş)")
    print(f"  Mimari         : 8 özellik")

    # ── Örnek Satır Çıktısı ───────────────────────────────────
    print(f"\n{'─'*65}")
    print("  İlk satır (Demo 1: MAPbI3):")
    atom_vals = X[0, :n_atom]
    for name, val in zip(ATOM_FEATURE_NAMES, atom_vals):
        print(f"    {name:<30} = {val:.4f}")

    if len(df) > 1:
        print(f"\n  İkinci satır (Demo 2: FA0.85Cs0.15Pb(I0.9Br0.1)3):")
        atom_vals2 = X[1, :n_atom]
        for name, val in zip(ATOM_FEATURE_NAMES, atom_vals2):
            print(f"    {name:<30} = {val:.4f}")

    if len(df) > 2:
        print(f"\n  Üçüncü satır (Demo 3: CsSnI3 — kurşunsuz):")
        atom_vals3 = X[2, :n_atom]
        for name, val in zip(ATOM_FEATURE_NAMES, atom_vals3):
            print(f"    {name:<30} = {val:.4f}")

    # ── Kaydet ────────────────────────────────────────────────
    os.makedirs("features", exist_ok=True)
    out_df = pd.DataFrame(X, columns=feat_names)
    out_df.to_csv("features/X_alignn_features.csv", index=False)
    print(f"\n✅ features/X_alignn_features.csv  ({X.shape[0]} satır × {X.shape[1]} sütun)")
    print("   → Bu dosyayı multi_branch_alignn.py'nin load_data() fonksiyonuna verin.")

    # Özellik adları listesi de kaydet
    pd.Series(feat_names).to_csv("features/alignn_feature_names.csv", index=False, header=False)
    print("✅ features/alignn_feature_names.csv")

    print(f"\n{'='*65}")
    print("  Türetme tamamlandı.")
    print(f"  Sonraki adım: X_alignn_features.csv → multi_branch_alignn.py")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
