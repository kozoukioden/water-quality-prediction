
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.impute import SimpleImputer
import os

# Çıktı klasörünü ayarla
OUTPUT_DIR = "outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("Veri seti yükleniyor...")
df = pd.read_csv("water_potability.csv")

# ==========================================
# 1. VERİ ANLAMA (DATA UNDERSTANDING)
# ==========================================
print("Veri anlama aşaması...")

# Genel Bilgiler
info_str = str(df.info())
desc = df.describe()
head = df.head()

# Tabloları kaydet
desc.to_csv(f"{OUTPUT_DIR}/1_tanimlayici_istatistikler.csv")
df.head().to_csv(f"{OUTPUT_DIR}/2_ilk_5_satir.csv")

# Eksik Veri Analizi
null_counts = df.isnull().sum()
null_counts.to_csv(f"{OUTPUT_DIR}/3_eksik_degerler.csv")

plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Eksik Veri Haritası")
plt.savefig(f"{OUTPUT_DIR}/gorsel_1_eksik_veri_haritasi.png")
plt.close()

# Hedef Değişken Dağılımı
plt.figure(figsize=(6, 4))
sns.countplot(x='Potability', data=df)
plt.title("İçilebilirlik Dağılımı (0: Hayır, 1: Evet)")
plt.savefig(f"{OUTPUT_DIR}/gorsel_2_hedef_degisken_dagilimi.png")
plt.close()

# Değişkenlerin Dağılımı
df.hist(figsize=(14, 10))
plt.suptitle("Değişkenlerin Histogram Dağılımları")
plt.savefig(f"{OUTPUT_DIR}/gorsel_3_histogramlar.png")
plt.close()

# Korelasyon Matrisi
plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Korelasyon Matrisi")
plt.savefig(f"{OUTPUT_DIR}/gorsel_4_korelasyon_matrisi.png")
plt.close()

# Korelasyon Tablosu
df.corr().to_csv(f"{OUTPUT_DIR}/4_korelasyon_tablosu.csv")


# ==========================================
# 2. VERİ HAZIRLIĞI (DATA PREPARATION)
# ==========================================
print("Veri hazırlığı aşaması...")

# Eksik verileri doldurma (Ortalama ile)
imputer = SimpleImputer(strategy='mean')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

# Aykırı Değerler (Boxplot) - Öncesi/Sonrası gerekebilir ama basit tutalım
plt.figure(figsize=(14, 8))
sns.boxplot(data=df_imputed, orient='h')
plt.title("Değişkenlerin Boxplot Gösterimi (Ölçeklendirme Öncesi)")
plt.savefig(f"{OUTPUT_DIR}/gorsel_5_boxplot.png")
plt.close()

# Özellikler ve Hedef
X = df_imputed.drop('Potability', axis=1)
y = df_imputed['Potability']

# Eğitim ve Test Seti
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 3. MODELLEME VE DEĞERLENDİRME
# ==========================================
print("Modelleme aşaması...")

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    print(f"{name} eğitiliyor...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(f"{OUTPUT_DIR}/model_sonuc_{name.replace(' ', '_')}.csv")
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": report['weighted avg']['precision'],
        "Recall": report['weighted avg']['recall'],
        "F1-Score": report['weighted avg']['f1-score']
    })
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel('Gerçek')
    plt.xlabel('Tahmin')
    plt.savefig(f"{OUTPUT_DIR}/gorsel_cm_{name.replace(' ', '_')}.png")
    plt.close()

    # ROC Curve
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {name}')
        plt.legend(loc="lower right")
        plt.savefig(f"{OUTPUT_DIR}/gorsel_roc_{name.replace(' ', '_')}.png")
        plt.close()

# Karşılaştırma Tablosu
results_df = pd.DataFrame(results)
results_df.to_csv(f"{OUTPUT_DIR}/5_model_karsilastirma_tablosu.csv", index=False)

print("Analiz tamamlandı. Tüm çıktılar 'outputs' klasörüne kaydedildi.")
