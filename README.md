# Klinik İlaç Etkileşimi Risk Sınıflandırma Karar Destek Sistemi (CDSS)

**Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi  
**Öğrenci:** Gökce Nur Baytar — 363425013  

---

## 1. Proje Amacı ve Genel Bakış
Bu proje; yenidoğandan 105+ yaşa kadar tüm yaşam döngüsündeki hastaların demografik özelliklerini, böbrek (eGFR) ve karaciğer (Child-Pugh) fonksiyonlarını, kronik hastalıklarını (ICD-10), alerjilerini, laboratuvar bulgularını ve eşzamanlı kullandıkları çoklu ilaç listesini analiz ederek **ilaç etkileşimi risk düzeyini (`Low`, `Moderate`, `High`)** sınıflandıran uçtan uca bir Klinik Karar Destek Sistemidir (CDSS).

Klasik yalnızca iki ilacı karşılaştıran statik modellerin aksine sistem, hastaya **sınırsız sayıda etken madde** eklenmesine olanak tanır ve ham ilaç isimlerini ezberlemek yerine ilaçların farmakolojik etki mekanizmaları üzerinden değerlendirme yapar.

---

## 2. İki Katmanlı Hibrit Sistem Mimarisi
Sistem, klinik güvenliği maksimize etmek ve uyarı yorgunluğunu azaltmak amacıyla iki katmanlı hibrit bir yapıda tasarlanmıştır:

1. **Katman 1 — Farmakolojik Bilgi ve Kural Motoru:**
   * **193 klinik etken maddenin** ATC sınıfı, CYP450 (`1A2, 2B6, 2C8, 2C9, 2C19, 2D6, 2E1, 3A4`) ve P-gp enzim rolleri, Dar Terapötik İndeks (NTI) durumu, renal/hepatik atılım yolları ve yetişkin/pediatrik (`mg/kg`) maksimum doz sınırlarını analiz eder.
   * Girilen $N$ adet ilacın tüm ikili kombinasyonlarını ($N \times (N-1) / 2$) **182 kanıtlı ikili etkileşim çifti** (158 Majör, 24 Orta) üzerinden tarar.
   * Polifarmasiye özgü kümülatif risk yüklerini hesaplar: **Nefrotoksik Üçlü Darbe (Triple Whammy: ACEi/ARB + Diüretik + NSAİİ)**, **Tisdale QTc Uzaması Skoru**, **ACB Antikolinerjik Bilişsel Yük Skoru**, **Serotonerjik Yük**, **SSS/Solunum Depresyonu Yükü** ve **Kümülatif Kanama Yükü**.
   * Pediatrik yaş kısıtlamaları, gebelik/emzirme kontrendikasyonları, geriatrik Beers/TIME riskleri, ICD-10 ilaç-hastalık uyuşmazlıkları ve alerji çakışmalarında mutlak güvenlik için **Sert Durdurma (Hard Stop)** üretir.

2. **Katman 2 — Makine Öğrenmesi Sınıflandırıcısı:**
   * Katman 1'den üretilen **55 klinik ve farmakolojik mekanizma özelliğini** girdi olarak alır.
   * Hasta bağlamına duyarlı risk olasılıklarını (`Low`, `Moderate`, `High`) tahmin eder.

---

## 3. Klasör Yapısı

```text
├── datasets/
│   ├── drug_knowledge_base.csv            # 193 klinik etken madde farmakoloji bilgi tabanı
│   ├── drug_interactions_kb.csv           # 182 kanıtlı ikili etkileşim ve mekanizma tablosu
│   ├── clinical_patient_cohort_raw.csv    # 10.060 kayıtlık ham yaşam boyu hasta kohortu
│   └── clinical_patient_cohort_clean.csv  # Temizlenmiş 9.988 kayıtlık analiz veri seti
├── notebooks/
│   ├── 01_veri_hazirlama_ve_eda.ipynb     # Veri temizleme, eGFR/BSA hesabı ve 5 farklı EDA grafiği
│   └── 02_modelleme_ve_degerlendirme.ipynb # Karar Ağacı, Naive Bayes, KNN, 5-Fold CV ve GridSearchCV
├── models/
│   └── clinical_risk_artifact.pkl         # Hiperparametre optimizasyonlu final pipeline ve şema
├── api/
│   ├── main.py                            # FastAPI hibrit karar destek servisi
│   └── index.html                         # Arama destekli ve sınırsız ilaç eklemeli web arayüzü
├── v1_prototip/                           # İlk aşama ikili ilaç prototip arşivi
└── README.md                              # Proje dokümantasyonu ve teknik sonuç raporu
```

---

## 4. Veri Hazırlama ve Keşifsel Veri Analizi (EDA)
`notebooks/01_veri_hazirlama_ve_eda.ipynb` içerisinde uygulanan adımlar:
* **Veri Temizleme:** Ham veri setindeki (`10.060` kayıt) 60 mükerrer (duplicate) satır ve geçersiz yaş girişleri (`age_days <= 0`) veri setinden çıkarılmıştır. Negatif vücut ağırlığı ve fizyolojik sınır dışındaki serum kreatinin (`>15 mg/dL`) değerleri `NaN` olarak işaretlenip hastanın kendi yaş grubunun (`Yenidogan`, `Bebek`, `Cocuk`, `Ergen`, `Yetiskin`, `Geriatrik`, `Ileri_Yas`, `100+_Yas`) medyan değerleriyle doldurulmuştur.
* **Klinik Özellik Mühendisliği:** Temizlenen antropometrik ve laboratuvar değerleriyle **Mosteller BSA** ve yaşa uygun **eGFR** (18 yaş altında *Bedside Schwartz*, 18 yaş ve üzerinde *CKD-EPI 2021*) yeniden hesaplanarak **9.988 temiz vaka** elde edilmiştir.
* **Görselleştirme:** Yaşam döngüsü yaş gruplarına göre risk dağılımı (*Bar/Countplot*), yaş yoğunluğu (*Histogram + KDE*), risk sınıfına göre eşzamanlı ilaç sayısı (*Boxplot*), yaş–eGFR ilişkisi (*Scatter*) ve klinik-farmakolojik özelliklerin korelasyon matrisi (*Heatmap*) raporlanmıştır.
![Keşifsel Veri Analizi Grafikleri](images/eda_grafikleri.png)

---

## 5. Modelleme ve Performans Değerlendirmesi
`notebooks/02_modelleme_ve_degerlendirme.ipynb` içerisinde veri sızıntısını (data leakage) önlemek amacıyla `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) yalnızca eğitim setine (%80) uygulanmış, 5-Katlı Katmanlı Çapraz Doğrulama (`StratifiedKFold`) ve `GridSearchCV` ile hiperparametre optimizasyonu gerçekleştirilmiştir:

| Model | Train Macro F1 | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 | High-Risk Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Karar Ağacı (Tuned — GridSearchCV)** | **0.9001** | **0.7978** | **0.8413** | **0.8075** | **0.8389** |
| Karar Ağacı (Varsayılan) | 1.0000 | 0.7848 | 0.8218 | 0.7848 | 0.8138 |
| KNN (K-Nearest Neighbors) | 0.7834 | 0.7109 | 0.7723 | 0.7122 | 0.6987 |
| Naive Bayes (GaussianNB) | 0.6348 | 0.6327 | 0.7082 | 0.6261 | 0.4582 |

* **Klinik Kritik Başarı (High-Risk Recall):** Hiperparametre ayarı sonrası varsayılan karar ağacındaki aşırı öğrenme (overfitting) giderilmiş; test setindeki 478 yüksek riskli vakanın **401'i (%83,89)** doğru yakalanmıştır.
![Confusion Matrix ve Model Karşılaştırması](images/model_performansi.png)

## Arayüz Görselleri
![Yüksek Risk Senaryosu — Böbreğe Üçlü Darbe](images/risk_yuksek.png)

![Düşük Risk Senaryosu — Sağlıklı Yetişkin](images/risk_dusuk.png)

![Orta Risk Senaryosu — Sigara ve Solunum Yetmezliği](images/risk_orta.png)

![İlac Listesi ve Rapor](images/ilaclar.png)

---

## 6. Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri yükleyin:
```bash
pip install fastapi uvicorn scikit-learn pandas numpy joblib matplotlib seaborn
```

2. FastAPI sunucusunu başlatın:
```bash
python -m uvicorn api.main:app --port 8001 --reload
```

3. Tarayıcı üzerinden erişin:
* **Klinik Web Arayüzü:** `http://127.0.0.1:8001`
* **API Dokümantasyonu (Swagger UI):** `http://127.0.0.1:8001/docs`