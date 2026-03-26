import pandas as pd
import numpy as np
import os
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

def preprocess_data(csv_path="data.csv"):
    print("Veri Ön İşleme (Faz 1) başlatılıyor...")
    df = pd.read_csv(csv_path, low_memory=False)
    
    # 1. Hedef Değişken ve Outlier Temizliği (Senin kodun)
    target_col = "JV_default_PCE"
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    df = df.dropna(subset=[target_col])
    
    df = df[(df[target_col] >= 0.5) & (df[target_col] <= 37.0)]
    
    formula_col = "Perovskite_composition_long_form"
    df = df.dropna(subset=[formula_col])
    
    # 2. KNN IMPUTER HAZIRLIĞI
    print("🤖 KNN Imputer ile eksik veriler dolduruluyor...")
    
    # Sadece sayısal sütunları seç (KNN kategorik verilerle çalışmaz)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Hedef değişkeni doldurma işlemine sokmuyoruz
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    # KNN mesafe hesapladığı için verilerin aynı ölçekte olması şarttır (Standardization)
    scaler = StandardScaler()
    df_numeric_scaled = scaler.fit_transform(df[numeric_cols])
    
    # KNN Imputer'ı çalıştır (n_neighbors=5 genelde iyi bir başlangıçtır)
    imputer = KNNImputer(n_neighbors=5)
    df_imputed_numeric = imputer.fit_transform(df_numeric_scaled)
    
    # Verileri geri ölçeklendir ve orijinal DF'e aktar
    df_imputed_final = scaler.inverse_transform(df_imputed_numeric)
    df[numeric_cols] = df_imputed_final

    print(f"✅ Sayısal sütunlardaki eksikler dolduruldu. Örnek sayısı: {len(df)}")
    
    # 3. Train/Val/Test Split (Senin kodun)
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df_shuffled)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    train_df = df_shuffled.iloc[:train_end]
    val_df = df_shuffled.iloc[train_end:val_end]
    test_df = df_shuffled.iloc[val_end:]
    
    os.makedirs("processed_data", exist_ok=True)
    train_df.to_csv("processed_data/train.csv", index=False)
    val_df.to_csv("processed_data/val.csv", index=False)
    test_df.to_csv("processed_data/test.csv", index=False)
    
    print(f"✅ Split tamamlandı: Train ({len(train_df)}), Val ({len(val_df)}), Test ({len(test_df)})")

if __name__ == "__main__":
    preprocess_data()