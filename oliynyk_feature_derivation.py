"""
Oliynyk Özellik Türetme Modülü
================================
Ham perovskite CSV verisinden (a_ions, b_ions, c_ions, katsayılar)
Oliynyk (2016) yöntemine karşılık gelen özellikler türetir.

Oliynyk yöntemi referansı:
  Oliynyk, A. O. et al. "High-Throughput Machine Learning-Driven Synthesis
  of Full-Heusler Compounds." Chem. Mater. 28, 7324–7331 (2016).

Yöntem özeti:
  Her element için literatürden alınan atomik/kimyasal özellikler
  (periyodik tablo kaynaklı) bileşime göre ağırlıklı istatistiklerle
  birleştirilir:
    - Ağırlıklı ortalama  (weighted mean)
    - Ağırlıklı varyans   (weighted variance)
    - Min / Maks farkı    (range)
    - Maksimum            (max)
    - Minimum             (min)

  Bu işlem A, B, X siteleri için ayrı ayrı ve tüm bileşim için
  bütünleşik biçimde uygulanır.

CSV'deki ilgili sütunlar:
  Perovskite_composition_a_ions              → örn: "MA" veya "FA; Cs"
  Perovskite_composition_a_ions_coefficients → örn: "1" veya "0.85; 0.15"
  Perovskite_composition_b_ions              → örn: "Pb"
  Perovskite_composition_b_ions_coefficients → örn: "1"
  Perovskite_composition_c_ions              → örn: "I" veya "I; Br"
  Perovskite_composition_c_ions_coefficients → örn: "3" veya "2.7; 0.3"
  Cell_architecture                          → "nip" veya "pin"

Çıktı:
  features_oliynyk/X_oliynyk_features.csv  →  her satır için türetilmiş özellikler
  features_oliynyk/oliynyk_feature_names.csv
"""

import numpy as np
import pandas as pd
import os

# ══════════════════════════════════════════════════════════════
# Oliynyk Elementi Özellik Tablosu
# ══════════════════════════════════════════════════════════════
# Her iyona/elemente 10 temel özellik atanmıştır.
# Kaynaklar:
#   - Shannon (1976): iyonik yarıçaplar
#   - Pauling (1932): elektronegatiflik
#   - WebElements / CRC Handbook: periyot, grup, atom ağırlığı,
#     iyonizasyon enerjisi, elektron afinitesi, erime noktası,
#     termal iletkenlik
#   - Organik katyonlar (MA, FA, vb.) için literatür tahmini
#
# Sütun sırası (10 özellik):
#   0: iyonik_yaricap_A       — Shannon etkin iyonik yarıçap (Å)
#   1: elektronegatiflik      — Pauling ölçeği
#   2: valans                 — tipik yük
#   3: atom_agirligi          — g/mol
#   4: periyot                — periyodik tablodaki periyot
#   5: grup                   — periyodik tablodaki grup (organikler için 0)
#   6: iyonizasyon_enerjisi   — 1. iyonizasyon enerjisi (eV); organikler yaklaşık
#   7: elektron_afinitesi     — eV; negatif değer enerji kazancı
#   8: erime_noktasi          — °C; organikler için ayrışma sıcaklığı
#   9: termal_iletkenlik      — W/(m·K); organikler için bileşik tahmini
# ══════════════════════════════════════════════════════════════

ION_DATA = {
    # ── A-site katyonlar ──────────────────────────────────────
    #           r_Å    EN    val  Mw     per  grp   IE1    EA   Tm     k
    "MA"  : (2.17, 3.05,  1, 32.07,  2,   0,  9.5,  0.0, 230,  0.2),  # methylammonium
    "FA"  : (2.53, 2.90,  1, 46.07,  2,   0,  9.2,  0.0, 250,  0.2),  # formamidinium
    "Cs"  : (1.88, 0.79,  1, 132.91, 6,   1,  3.894, 0.472, 28.5, 36.0),
    "Rb"  : (1.72, 0.82,  1, 85.47,  5,   1,  4.177, 0.486, 39.3, 58.2),
    "K"   : (1.64, 0.82,  1, 39.10,  4,   1,  4.341, 0.502, 63.5, 102.5),
    "Na"  : (1.39, 0.93,  1, 22.99,  3,   1,  5.139, 0.548, 97.8, 141.0),
    "Li"  : (0.92, 0.98,  1,  6.94,  2,   1,  5.392, 0.618, 180.5, 84.8),
    "Ag"  : (1.29, 1.93,  1, 107.87, 5,  11,  7.576, 1.302, 961.8, 429.0),
    "Tl"  : (1.73, 2.04,  1, 204.38, 6,  13,  6.108, 0.200, 304.0, 46.1),
    "DMA" : (2.72, 3.10,  1, 46.09,  2,   0,  9.0,  0.0,  200,  0.2),  # dimethylammonium
    "EA"  : (2.74, 3.20,  1, 46.09,  2,   0,  9.2,  0.0,  205,  0.2),  # ethylammonium
    "GA"  : (2.78, 3.15,  1, 59.07,  2,   0,  9.3,  0.0,  210,  0.2),  # guanidinium

    # ── B-site katyonlar ──────────────────────────────────────
    "Pb"  : (1.19, 2.33,  2, 207.20, 6,  14,  7.417, 0.364, 327.5, 35.3),
    "Sn"  : (1.10, 1.96,  2, 118.71, 5,  14,  7.344, 1.112, 231.9, 66.8),
    "Ge"  : (0.73, 2.01,  2,  72.63, 4,  14,  7.900, 1.233,  938.2, 60.2),
    "Bi"  : (1.03, 2.02,  3, 208.98, 6,  15,  7.289, 0.946,  271.3, 7.97),
    "Sb"  : (0.76, 2.05,  3, 121.76, 5,  15,  8.608, 1.047,  630.6, 24.4),
    "In"  : (0.80, 1.78,  3, 114.82, 5,  13,  5.786, 0.300,  156.6, 81.8),
    "Ti"  : (0.61, 1.54,  4,  47.87, 4,   4,  6.828, 0.079, 1668,   21.9),
    "Zr"  : (0.72, 1.33,  4,  91.22, 5,   4,  6.634, 0.426, 1855,   22.6),
    "Hf"  : (0.71, 1.30,  4, 178.49, 6,   4,  6.825, 0.017, 2233,   23.0),
    "Mn"  : (0.83, 1.55,  2,  54.94, 4,   7,  7.434, 0.000, 1246,    7.81),
    "Co"  : (0.75, 1.88,  2,  58.93, 4,   9,  7.881, 0.662, 1495,  100.0),
    "Ni"  : (0.69, 1.91,  2,  58.69, 4,  10,  7.640, 1.156, 1455,   90.9),
    "Cu"  : (0.73, 1.90,  2,  63.55, 4,  11,  7.727, 1.235, 1085,  401.0),
    "Fe"  : (0.78, 1.83,  2,  55.85, 4,   8,  7.902, 0.151, 1538,   80.4),
    "Eu"  : (1.17, 1.20,  2, 151.96, 6,   0,  5.670, 0.864,  822,   13.9),
    "Au"  : (1.37, 2.54,  1, 196.97, 6,  11,  9.226, 2.309, 1064,  318.0),

    # ── X-site anyonlar ───────────────────────────────────────
    "I"   : (2.20, 2.66, -1, 126.90, 5,  17, 10.451, 3.059,  113.7,  0.449),
    "Br"  : (1.96, 2.96, -1,  79.90, 4,  17, 11.814, 3.364,  -7.2,   0.122),
    "Cl"  : (1.81, 3.16, -1,  35.45, 3,  17, 12.968, 3.617, -101.5,  0.089),
    "F"   : (1.33, 3.98, -1,  19.00, 2,  17, 17.423, 3.401, -219.6,  0.028),
    "SCN" : (2.17, 2.58, -1,  58.08, 3,   0,  9.0,   2.50,   -57,    0.17),   # thiocyanate
    "BF4" : (2.28, 3.20, -1,  86.81, 2,   0, 15.0,   3.50,  -130,    0.10),
    "PF6" : (2.45, 3.20, -1, 144.96, 3,   0, 12.5,   3.50,   -75,    0.10),
}

# Bilinmeyen iyonlar için varsayılan (tüm sitelerin ortalaması)
DEFAULT_ION = (1.50, 2.20, 1, 100.0, 4, 10, 8.0, 1.0, 500, 30.0)

# Özellik isimleri (ION_DATA sütun sırası)
ELEMENT_PROP_NAMES = [
    "ionic_radius",
    "electronegativity",
    "valence",
    "atomic_weight",
    "period",
    "group",
    "ionization_energy",
    "electron_affinity",
    "melting_point",
    "thermal_conductivity",
]

N_ELEM_PROPS = len(ELEMENT_PROP_NAMES)  # 10


# ══════════════════════════════════════════════════════════════
# Yardımcı: Kompozisyon Ayrıştırma
# ══════════════════════════════════════════════════════════════

def parse_ions(ion_str, coeff_str):
    """
    "MA; Cs"  +  "0.85; 0.15"  →  {"MA": 0.85, "Cs": 0.15}
    Birden fazla ayraç formatını tolere eder: "; " "," " >> " "|"
    """
    if pd.isna(ion_str) or str(ion_str).strip() in ("", "Unknown", "nan"):
        return {}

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


# ══════════════════════════════════════════════════════════════
# Oliynyk Temel İstatistik Agregasyonu
# ══════════════════════════════════════════════════════════════

def oliynyk_stats(ion_dict):
    """
    Bir iyon sözlüğü ({"ion": katsayı}) için Oliynyk (2016) istatistiklerini hesaplar.

    Her elementel özellik (N_ELEM_PROPS = 10) için döndürülen 5 istatistik:
      - weighted_mean  : ağırlıklı ortalama
      - weighted_var   : ağırlıklı varyans
      - range          : maks - min
      - max_val        : maksimum
      - min_val        : minimum

    Toplam: 10 özellik × 5 istatistik = 50 değer

    Boş sözlük için sıfır vektörü döner.
    """
    if not ion_dict:
        return np.zeros(N_ELEM_PROPS * 5, dtype=np.float32)

    ions   = list(ion_dict.keys())
    coeffs = np.array([ion_dict[i] for i in ions], dtype=np.float32)

    # Normalize katsayılar (molar fraksiyona çevir)
    total  = coeffs.sum()
    w      = coeffs / (total + 1e-10)

    # Özellik matrisi: (n_ions × n_props)
    prop_matrix = np.array(
        [ION_DATA.get(ion, DEFAULT_ION) for ion in ions],
        dtype=np.float32
    )  # shape: (n_ions, 10)

    # ── 5 Oliynyk istatistiği ──────────────────────────────────
    # Ağırlıklı ortalama
    w_mean = (w[:, None] * prop_matrix).sum(axis=0)          # (10,)

    # Ağırlıklı varyans: Σ w_i (x_i - μ)²
    diff   = prop_matrix - w_mean[None, :]
    w_var  = (w[:, None] * diff ** 2).sum(axis=0)            # (10,)

    # Min, Maks, Range
    p_max  = prop_matrix.max(axis=0)                         # (10,)
    p_min  = prop_matrix.min(axis=0)                         # (10,)
    p_rng  = p_max - p_min                                   # (10,)

    # Sıra: mean | var | range | max | min → (50,)
    result = np.concatenate([w_mean, w_var, p_rng, p_max, p_min])
    return result.astype(np.float32)


def oliynyk_stat_names(site_label):
    """
    Belirli bir site (A, B, X) için Oliynyk istatistik isimlerini üretir.
    Toplam: 10 × 5 = 50 isim
    """
    names = []
    for stat in ["wmean", "wvar", "range", "max", "min"]:
        for prop in ELEMENT_PROP_NAMES:
            names.append(f"{site_label}_{stat}_{prop}")
    return names


# ══════════════════════════════════════════════════════════════
# Çiftler Arası Türetilmiş Özellikler
# ══════════════════════════════════════════════════════════════

def compute_pairwise_features(a_stats, b_stats, x_stats):
    """
    Oliynyk'in site-çifti özellikleri:
      - A–B farkı (mean özellikleri)
      - B–X farkı (bağ oluşumu için kritik)
      - A–X farkı

    Her çift için 10 özellik → toplam 30 türetilmiş özellik.
    Sadece 'wmean' bölümü (ilk 10) kullanılır.
    """
    a_mean = a_stats[:N_ELEM_PROPS]
    b_mean = b_stats[:N_ELEM_PROPS]
    x_mean = x_stats[:N_ELEM_PROPS]

    ab_diff = np.abs(a_mean - b_mean)
    bx_diff = np.abs(b_mean - x_mean)
    ax_diff = np.abs(a_mean - x_mean)

    return np.concatenate([ab_diff, bx_diff, ax_diff])


def pairwise_feature_names():
    names = []
    for pair in ["AB", "BX", "AX"]:
        for prop in ELEMENT_PROP_NAMES:
            names.append(f"pair_{pair}_diff_{prop}")
    return names


# ══════════════════════════════════════════════════════════════
# Bütünleşik Bileşim Özellikleri (Tüm ABX3)
# ══════════════════════════════════════════════════════════════

def compute_global_composition_features(a_dict, b_dict, x_dict):
    """
    Tüm iyon sözlüklerini birleştirip (A + B + X) Oliynyk istatistiklerini uygular.
    Bileşim genelindeki ortalama, varyans, vb. yakalanır.

    Toplam: 50 özellik
    """
    combined = {}
    for d in [a_dict, b_dict, x_dict]:
        for ion, coeff in d.items():
            combined[ion] = combined.get(ion, 0.0) + coeff

    return oliynyk_stats(combined)


def global_composition_feature_names():
    return oliynyk_stat_names("global")


# ══════════════════════════════════════════════════════════════
# Goldschmidt & Oktahedral Faktörler (Oliynyk'e Entegre)
# ══════════════════════════════════════════════════════════════

def compute_structural_descriptors(a_stats, b_stats, x_stats):
    """
    Yapısal tanımlayıcılar — Oliynyk özellik setinin standart eklentileri:
      - Goldschmidt tolerans faktörü τ
      - Oktahedral faktör μ
      - Tolerans sapması |τ - 1|
      - EN farkı B–X (iyonisite proxy)
      - EN farkı A–X
      - Ortalama iyonik yarıçap farkı A–B, B–X
      - Valans uyumsuzluğu (charge balance proxy)
      - Karmaşıklık skoru (site başına benzersiz iyon sayısı)

    Toplam: 9 özellik
    """
    rA  = a_stats[0]   # wmean_ionic_radius
    rB  = b_stats[0]
    rX  = x_stats[0]
    enB = b_stats[1]   # wmean_electronegativity
    enX = x_stats[1]
    enA = a_stats[1]
    valA = a_stats[2]  # wmean_valence
    valB = b_stats[2]
    valX = x_stats[2]

    eps = 1e-6
    goldschmidt   = (rA + rX) / (np.sqrt(2) * (rB + rX) + eps)
    octahedral    = rB / (rX + eps)
    tol_deviation = abs(goldschmidt - 1.0)
    en_diff_bx    = abs(enB - enX)
    en_diff_ax    = abs(enA - enX)
    r_diff_ab     = abs(rA - rB)
    r_diff_bx     = abs(rB - rX)
    # Yük dengesi proxy: |z_A + z_B + z_X| → 0 ise dengeli
    charge_balance = abs(valA + valB + valX * 3)
    # Ortalama elektron afinite farkı B–X
    eaB = b_stats[7]  # wmean_electron_affinity
    eaX = x_stats[7]
    ea_diff_bx = abs(eaB - eaX)

    return np.array([
        goldschmidt, octahedral, tol_deviation,
        en_diff_bx, en_diff_ax,
        r_diff_ab, r_diff_bx,
        charge_balance, ea_diff_bx,
    ], dtype=np.float32)


STRUCTURAL_FEATURE_NAMES = [
    "goldschmidt_tolerance",
    "octahedral_factor",
    "tolerance_deviation",
    "en_diff_BX",
    "en_diff_AX",
    "r_diff_AB",
    "r_diff_BX",
    "charge_balance_proxy",
    "ea_diff_BX",
]


# ══════════════════════════════════════════════════════════════
# Mimari Özellikleri
# ══════════════════════════════════════════════════════════════

def compute_architecture_features(row):
    """
    Cell_architecture (nip/pin) ve diğer yapısal
    mimari bilgilerini sayısallaştırır.
    """
    arch = str(row.get("Cell_architecture", "")).strip().lower()
    feats = {
        "is_nip"            : 1.0 if arch == "nip"  else 0.0,
        "is_pin"            : 1.0 if arch == "pin"  else 0.0,
        "is_flexible"       : 1.0 if str(row.get("Cell_flexible", "")).strip().lower() == "true" else 0.0,
        "is_semitransparent": 1.0 if str(row.get("Cell_semitransparent", "")).strip().lower() == "true" else 0.0,
        "is_3d_perovskite"  : 1.0 if str(row.get("Perovskite_dimension_3D", "")).strip().lower() == "true" else 0.0,
        "is_2d_perovskite"  : 1.0 if str(row.get("Perovskite_dimension_2D", "")).strip().lower() == "true" else 0.0,
        "is_inorganic"      : 1.0 if str(row.get("Perovskite_composition_inorganic", "")).strip().lower() == "true" else 0.0,
        "is_leadfree"       : 1.0 if str(row.get("Perovskite_composition_leadfree", "")).strip().lower() == "true" else 0.0,
    }
    return np.array(list(feats.values()), dtype=np.float32), list(feats.keys())


# ══════════════════════════════════════════════════════════════
# Ana İşlev: Tek Satır → Oliynyk Özellik Vektörü
# ══════════════════════════════════════════════════════════════

def extract_oliynyk_features(row):
    """
    Bir CSV satırından tüm Oliynyk özelliklerini çıkarır.

    Özellik bloklarının özeti:
      ┌────────────────────────────────────────────┬────────┐
      │ Blok                                       │ Boyut  │
      ├────────────────────────────────────────────┼────────┤
      │ A-site  Oliynyk istatistikleri (50)        │   50   │
      │ B-site  Oliynyk istatistikleri (50)        │   50   │
      │ X-site  Oliynyk istatistikleri (50)        │   50   │
      │ Global (ABX3) Oliynyk istatistikleri (50)  │   50   │
      │ Çiftler arası fark özellikleri (30)        │   30   │
      │ Yapısal tanımlayıcılar (9)                 │    9   │
      │ Mimari özellikleri (8)                     │    8   │
      ├────────────────────────────────────────────┼────────┤
      │ TOPLAM                                     │  247   │
      └────────────────────────────────────────────┴────────┘

    Döndürür: (feature_vector, feature_names)
    """
    # 1) İyon sözlüklerini oluştur
    a_dict = parse_ions(
        row.get("Perovskite_composition_a_ions"),
        row.get("Perovskite_composition_a_ions_coefficients")
    )
    b_dict = parse_ions(
        row.get("Perovskite_composition_b_ions"),
        row.get("Perovskite_composition_b_ions_coefficients")
    )
    x_dict = parse_ions(
        row.get("Perovskite_composition_c_ions"),
        row.get("Perovskite_composition_c_ions_coefficients")
    )

    # Bilinmiyorsa MAPbI3 varsayılanı kullan
    if not a_dict: a_dict = {"MA": 1.0}
    if not b_dict: b_dict = {"Pb": 1.0}
    if not x_dict: x_dict = {"I":  3.0}

    # 2) Site bazlı Oliynyk istatistikleri (her biri 50 özellik)
    a_stats = oliynyk_stats(a_dict)
    b_stats = oliynyk_stats(b_dict)
    x_stats = oliynyk_stats(x_dict)
    a_names = oliynyk_stat_names("A")
    b_names = oliynyk_stat_names("B")
    x_names = oliynyk_stat_names("X")

    # 3) Global bileşim istatistikleri (50 özellik)
    g_stats = compute_global_composition_features(a_dict, b_dict, x_dict)
    g_names = global_composition_feature_names()

    # 4) Çiftler arası fark özellikleri (30 özellik)
    pw_feats = compute_pairwise_features(a_stats, b_stats, x_stats)
    pw_names = pairwise_feature_names()

    # 5) Yapısal tanımlayıcılar (9 özellik)
    struct_feats = compute_structural_descriptors(a_stats, b_stats, x_stats)
    struct_names = STRUCTURAL_FEATURE_NAMES

    # 6) Mimari özellikleri (8 özellik)
    arch_feats, arch_names = compute_architecture_features(row)

    # 7) Birleştir
    all_feats = np.concatenate([
        a_stats, b_stats, x_stats,
        g_stats,
        pw_feats,
        struct_feats,
        arch_feats,
    ])
    all_names = (
        a_names + b_names + x_names +
        g_names +
        pw_names +
        list(struct_names) +
        arch_names
    )

    return all_feats, all_names


# ══════════════════════════════════════════════════════════════
# Toplu İşlem: Tüm Veri Seti
# ══════════════════════════════════════════════════════════════

def build_oliynyk_feature_matrix(df):
    """
    DataFrame → Oliynyk özellik matrisi (N × F).
    Döndürür: (X numpy array, feature_names list)
    """
    rows   = []
    names  = None
    errors = 0

    for i, (_, row) in enumerate(df.iterrows()):
        try:
            feats, feat_names = extract_oliynyk_features(row)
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
    print("  Oliynyk Özellik Türetme Modülü")
    print("  Site İstatistikleri │ Çiftler Arası │ Yapısal Tanımlayıcılar")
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
    print(f"\nOliynyk özellik türetme başlıyor ({len(df)} satır)...")
    X, feat_names = build_oliynyk_feature_matrix(df)

    print(f"\n{'─'*65}")
    print(f"  Özellik matrisi boyutu : {X.shape}")
    print(f"  Toplam özellik sayısı  : {len(feat_names)}")

    # Blok boyutları
    n_site  = N_ELEM_PROPS * 5          # 50 (her site için)
    n_glob  = N_ELEM_PROPS * 5          # 50
    n_pair  = N_ELEM_PROPS * 3          # 30
    n_strct = len(STRUCTURAL_FEATURE_NAMES)  # 9
    n_arch  = 8

    print(f"\n  A-site  Oliynyk istatistikleri : {n_site} özellik")
    print(f"  B-site  Oliynyk istatistikleri : {n_site} özellik")
    print(f"  X-site  Oliynyk istatistikleri : {n_site} özellik")
    print(f"  Global  Oliynyk istatistikleri : {n_glob} özellik")
    print(f"  Çiftler arası fark             : {n_pair} özellik")
    print(f"  Yapısal tanımlayıcılar         : {n_strct} özellik")
    print(f"  Mimari                         : {n_arch} özellik")
    print(f"  {'─'*40}")
    print(f"  TOPLAM                         : {n_site*3 + n_glob + n_pair + n_strct + n_arch} özellik")

    # ── Örnek Satır Çıktısı ───────────────────────────────────
    print(f"\n{'─'*65}")
    print("  İlk satır yapısal tanımlayıcıları (Demo 1: MAPbI3):")
    struct_start = n_site * 3 + n_glob + n_pair
    struct_vals  = X[0, struct_start : struct_start + n_strct]
    for name, val in zip(STRUCTURAL_FEATURE_NAMES, struct_vals):
        print(f"    {name:<30} = {val:.4f}")

    if len(df) > 1:
        print(f"\n  İkinci satır yapısal tanımlayıcıları (Demo 2: FA0.85Cs0.15Pb(I0.9Br0.1)3):")
        struct_vals2 = X[1, struct_start : struct_start + n_strct]
        for name, val in zip(STRUCTURAL_FEATURE_NAMES, struct_vals2):
            print(f"    {name:<30} = {val:.4f}")

    if len(df) > 2:
        print(f"\n  Üçüncü satır yapısal tanımlayıcıları (Demo 3: CsSnI3 — kurşunsuz):")
        struct_vals3 = X[2, struct_start : struct_start + n_strct]
        for name, val in zip(STRUCTURAL_FEATURE_NAMES, struct_vals3):
            print(f"    {name:<30} = {val:.4f}")

    # A-site wmean özellikleri örneği
    print(f"\n{'─'*65}")
    print("  A-site ağırlıklı ortalamalar (Demo 1: MAPbI3):")
    for i, prop in enumerate(ELEMENT_PROP_NAMES):
        print(f"    A_wmean_{prop:<25} = {X[0, i]:.4f}")

    # ── Kaydet ────────────────────────────────────────────────
    os.makedirs("features_oliynyk", exist_ok=True)

    out_df = pd.DataFrame(X, columns=feat_names)
    out_df.to_csv("features_oliynyk/X_oliynyk_features.csv", index=False)
    print(f"\n✅ features_oliynyk/X_oliynyk_features.csv  ({X.shape[0]} satır × {X.shape[1]} sütun)")
    print("   → Bu dosyayı modelleme pipeline'ınızın load_data() fonksiyonuna verin.")

    pd.Series(feat_names).to_csv(
        "features_oliynyk/oliynyk_feature_names.csv",
        index=False, header=False
    )
    print("✅ features_oliynyk/oliynyk_feature_names.csv")

    print(f"\n{'='*65}")
    print("  Oliynyk özellik türetme tamamlandı.")
    print(f"  Sonraki adım: X_oliynyk_features.csv → modelleme pipeline'ı")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
