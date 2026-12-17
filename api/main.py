import math
import os
from pathlib import Path
from itertools import combinations
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="İlaç Etkileşimi Risk Sınıflandırma CDSS API",
    description="İki katmanlı hibrit klinik karar destek sistemi (Farmakoloji Bilgi Motoru + Makine Öğrenmesi + AI Klinik Yorumlayıcı)",
    version="2.4.0",
)

artifact = joblib.load(BASE_DIR / "models" / "clinical_risk_artifact.pkl")
pipeline = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
DIAGNOSES_LIST = artifact["diagnoses_list"]
ALLERGIES_LIST = artifact["allergies_list"]

df_drugs = pd.read_csv(BASE_DIR / "datasets" / "drug_knowledge_base.csv").fillna("")
drug_dict = df_drugs.set_index("drug").to_dict(orient="index")

df_ddi = pd.read_csv(BASE_DIR / "datasets" / "drug_interactions_kb.csv")
ddi_lookup = {
    tuple(sorted((row["drug_1"], row["drug_2"]))): (row["severity"], row["mechanism"])
    for _, row in df_ddi.iterrows()
}

RISK_TR = {"Low": "Düşük", "Moderate": "Orta", "High": "Yüksek"}
RISK_RANK = {"Low": 0, "Moderate": 1, "High": 2}
RISK_SUMMARY = {
    "Low": "Düşük klinik etkileşim riski. Mevcut hasta profili ve ilaç kombinasyonu için standart takip yeterlidir.",
    "Moderate": "Orta düzey klinik etkileşim riski. Doz ayarı, alternatif etken madde veya yakın klinik/laboratuvar takibi önerilir.",
    "High": "Yüksek klinik etkileşim riski! Ciddi yan etki, aşırı doz veya kontrendikasyon olasılığı nedeniyle hekim/eczacı müdahalesi gereklidir.",
}

AGE_GROUP_TR = {
    "Yenidogan": "Yenidoğan (0–28 gün)",
    "Bebek": "Bebek (1 ay–2 yaş)",
    "Cocuk": "Çocuk (2–12 yaş)",
    "Ergen": "Ergen (12–18 yaş)",
    "Yetiskin": "Yetişkin (18–65 yaş)",
    "Geriatrik": "Yaşlı / Geriatrik (65–85 yaş)",
    "Ileri_Yas": "İleri Yaş (85–100 yaş)",
    "100+_Yas": "100+ Yaş",
}

DRUG_CLASS_TR = {
    "anticoagulant": "Kan Sulandırıcı",
    "doac": "Yeni Nesil Kan Sulandırıcı",
    "lmwh": "Kan Sulandırıcı İğne",
    "antiplatelet_nsaid": "Kan Sulandırıcı / Ağrı Kesici",
    "antiplatelet": "Pıhtı Önleyici",
    "antifibrinolytic": "Kanama Durdurucu",
    "nsaid": "Ağrı Kesici / İltihap Giderici",
    "cox2_inhibitor": "Seçici Ağrı Kesici (COX-2)",
    "analgesic": "Ağrı Kesici / Ateş Düşürücü",
    "muscle_relaxant": "Kas Gevşetici",
    "antigout": "Gut İlacı",
    "dmard": "Romatizma / Bağışıklık İlacı",
    "opioid": "Kuvvetli Ağrı Kesici (Opioid)",
    "triptan": "Migren İlacı",
    "ergot": "Migren İlacı (Ergot)",
    "benzodiazepine": "Sakinleştirici / Uyku İlacı",
    "z_drug": "Uyku İlacı",
    "gabapentinoid": "Sinir Ağrısı / Sara İlacı",
    "ssri": "Antidepresan (SSRI)",
    "snri": "Antidepresan (SNRI)",
    "antidepressant": "Antidepresan",
    "tca": "Eski Nesil Antidepresan",
    "antipsychotic": "Psikiyatri İlacı (Antipsikotik)",
    "antihistamine_gen1": "Uyku Yapan Alerji İlacı",
    "antihistamine_gen2": "Alerji İlacı",
    "acei": "Tansiyon İlacı (ACEi)",
    "arb": "Tansiyon İlacı (ARB)",
    "arni": "Kalp Yetmezliği İlacı",
    "loop_diuretic": "Güçlü İdrar Söktürücü",
    "thiazide_diuretic": "İdrar Söktürücü",
    "k_sparing_diuretic": "Potasyum Tutan İdrar Söktürücü",
    "beta_blocker_sel": "Kalp / Tansiyon İlacı (Beta Bloker)",
    "beta_blocker_nonsel": "Kalp / Tansiyon İlacı (Seçici Olmayan)",
    "antiarrhythmic": "Kalp Ritmi İlacı",
    "ccb_nondhp": "Kalp / Tansiyon İlacı (KKB)",
    "ccb_dhp": "Tansiyon İlacı (KKB)",
    "cardiac_glycoside": "Kalp Güçlendirici",
    "antianginal": "Kalp Hızı Düzenleyici",
    "nitrate": "Damar Genişletici",
    "alpha_blocker": "Tansiyon / Prostat İlacı",
    "statin": "Kolesterol İlacı (Statin)",
    "fibrate": "Trigliserid İlacı",
    "biguanide": "Şeker İlacı",
    "sglt2_inhibitor": "Şeker / Kalp İlacı",
    "dpp4_inhibitor": "Şeker İlacı",
    "sulfonylurea": "Şeker Düşürücü",
    "meglitinide": "Şeker Düşürücü",
    "tzd": "Şeker İlacı",
    "glp1_agonist": "Şeker / Kilo İlacı",
    "insulin": "İnsülin",
    "thyroid": "Tiroid Hormonu",
    "antithyroid": "Tiroid Baskılayıcı",
    "corticosteroid": "Kortizon",
    "penicillin": "Antibiyotik (Penisilin)",
    "cephalosporin": "Antibiyotik (Sefalosporin)",
    "carbapenem": "Güçlü Antibiyotik (Karbapenem)",
    "macrolide": "Antibiyotik (Makrolid)",
    "fluoroquinolone": "Antibiyotik (Florokinolon)",
    "tetracycline": "Antibiyotik (Tetrasiklin)",
    "lincosamide": "Antibiyotik",
    "nitroimidazole": "Enfeksiyon İlacı",
    "nitrofuran": "İdrar Yolu Antibiyotiği",
    "phosphonic": "İdrar Yolu Antibiyotiği",
    "sulfonamide_abx": "Antibiyotik (Sülfonamid)",
    "oxazolidinone": "Özel Antibiyotik",
    "aminoglycoside": "Güçlü Antibiyotik",
    "glycopeptide": "Hastane Antibiyotiği",
    "rifamycin": "Verem / Enfeksiyon Antibiyotiği",
    "antimycobacterial": "Verem İlacı",
    "azole_antifungal": "Mantar İlacı",
    "antiviral": "Virüs İlacı",
    "antiepileptic": "Sara (Epilepsi) İlacı",
    "mood_stabilizer": "Duygudurum Düzenleyici",
    "antiparkinson": "Parkinson İlacı",
    "maob_inhibitor": "Parkinson İlacı (MAO-B)",
    "cholinesterase_inh": "Alzheimer / Demans İlacı",
    "nmda_antagonist": "Alzheimer / Demans İlacı",
    "ppi": "Mide Koruyucu (PPI)",
    "h2_blocker": "Mide Koruyucu",
    "prokinetic": "Bulantı / Mide İlacı",
    "antiemetic_5ht3": "Bulantı İlacı",
    "antidiarrheal": "İshal İlacı",
    "beta2_agonist": "Nefes Açıcı",
    "inhaled_steroid": "Astım Kortizonu",
    "leukotriene_ant": "Astım / Alerji İlacı",
    "xanthine": "Nefes Açıcı (Teofilin)",
    "anticholinergic_inh": "KOAH Nefes Açıcı",
    "immunosuppressant": "Bağışıklık Baskılayıcı",
}

DX_CATALOG = [
    {"id": "heart_failure", "label": "Kalp Yetmezliği (I50)", "core": True},
    {"id": "asthma", "label": "Astım / KOAH (J45)", "core": True},
    {"id": "respiratory_failure", "label": "Akciğer / Solunum Yetmezliği (J96)", "core": True},
    {"id": "hypertension", "label": "Hipertansiyon (I10)", "core": True},
    {"id": "gi_bleed", "label": "Mide Kanaması / Ülser (K25)", "core": True},
    {"id": "epilepsy", "label": "Epilepsi / Sara (G40)", "core": True},
    {"id": "diabetes", "label": "Diyabet / Şeker (E11)", "core": True},
    {"id": "arrhythmia", "label": "Kalp Ritmi Bozukluğu (I49)", "core": True},
    {"id": "ckd", "label": "Kronik Böbrek Hastalığı (N18)", "core": True},
    {"id": "cirrhosis", "label": "Siroz / Karaciğer Yetmezliği (K74)", "core": True},
    {"id": "dementia", "label": "Demans / Alzheimer (F00)", "core": False},
    {"id": "parkinson", "label": "Parkinson Hastalığı (G20)", "core": False},
    {"id": "coronary_artery_disease", "label": "Koroner Arter / Kalp Damar Hastalığı (I25)", "core": False},
    {"id": "sleep_apnea", "label": "Uyku Apnesi Sendromu (G47.3)", "core": False},
    {"id": "glaucoma", "label": "Göz Tansiyonu / Glokom (H40)", "core": False},
    {"id": "bph", "label": "Prostat Büyümesi / BPH (N40)", "core": False},
    {"id": "gout", "label": "Gut Hastalığı (M10)", "core": False},
    {"id": "hypothyroidism", "label": "Tiroid Yetmezliği / Hipotiroidi (E03)", "core": False},
    {"id": "hyperthyroidism", "label": "Aşırı Tiroid / Hipertiroidi (E05)", "core": False},
    {"id": "myasthenia_gravis", "label": "Myastenia Gravis / Kas Güçsüzlüğü (G70)", "core": False},
    {"id": "osteoporosis", "label": "Kemik Erimesi / Osteoporoz (M81)", "core": False},
    {"id": "thrombosis", "label": "Pıhtı / Emboli Öyküsü (I82)", "core": False},
    {"id": "depression_bipolar", "label": "Depresyon / Bipolar Bozukluk (F32)", "core": False},
    {"id": "anemia_bleeding", "label": "Anemi / Kanama Bozukluğu (D68)", "core": False},
    {"id": "immunosuppression", "label": "Bağışıklık Yetmezliği / Kanser Tedavisi (D84)", "core": False},
]
DX_TR = {item["id"]: item["label"] for item in DX_CATALOG}

EXTRA_DX_RULES = {
    "respiratory_failure": {
        "classes": {"opioid", "benzodiazepine", "z_drug", "gabapentinoid", "beta_blocker_nonsel"},
        "critical_classes": {"opioid", "benzodiazepine"},
        "detail": "Akciğer / solunum yetmezliği olan hastada nefes alma merkezini baskılayarak tehlikeli solunum yavaşlamasına yol açabilir.",
    },
    "sleep_apnea": {
        "classes": {"opioid", "benzodiazepine", "z_drug", "gabapentinoid"},
        "critical_classes": {"opioid", "benzodiazepine"},
        "detail": "Uyku apnesi olan hastada gece solunum durmalarını ve oksijen düşüşünü ağırlaştırabilir.",
    },
    "hypertension": {
        "classes": {"nsaid", "cox2_inhibitor", "corticosteroid", "snri", "ergot"},
        "detail": "Vücutta su/tuz tutulumu veya damar büzüşmesi yaparak tansiyonu yükseltebilir ve tansiyon ilaçlarının etkisini azaltabilir.",
    },
    "coronary_artery_disease": {
        "classes": {"nsaid", "cox2_inhibitor", "triptan", "ergot", "tca"},
        "drugs": {"cilostazol"},
        "detail": "Kalp damar hastalığında damar kasılması, göğüs ağrısı veya kalp krizi/pıhtı riskini artırabilir.",
    },
    "glaucoma": {
        "classes": {"tca", "antihistamine_gen1", "corticosteroid", "anticholinergic_inh"},
        "drugs": {"topiramate"},
        "min_acb": 2,
        "detail": "Göz içi basıncını artırarak ani göz tansiyonu (glokom) krizini tetikleyebilir.",
    },
    "bph": {
        "classes": {"tca", "antihistamine_gen1", "muscle_relaxant"},
        "min_acb": 2,
        "detail": "Prostat büyümesi olan hastalarda mesane boşalmasını zorlaştırıp idrar yapamama sorununa yol açabilir.",
    },
    "gout": {
        "classes": {"thiazide_diuretic", "loop_diuretic"},
        "drugs": {"aspirin", "cyclosporine"},
        "detail": "Kanda ürik asit düzeyini artırarak ağrılı gut atağını tetikleyebilir.",
    },
    "hypothyroidism": {
        "drugs": {"amiodarone", "lithium"},
        "detail": "Tiroid bezinin çalışmasını daha da yavaşlatabilir; düzenli tiroid (TSH) kan testi gerekir.",
    },
    "hyperthyroidism": {
        "classes": {"beta2_agonist", "xanthine"},
        "drugs": {"amiodarone", "levothyroxine"},
        "detail": "Aşırı çalışan tiroid durumunda çarpıntı, titreme ve kalp ritim bozukluğunu şiddetlendirebilir.",
    },
    "myasthenia_gravis": {
        "classes": {"fluoroquinolone", "macrolide", "aminoglycoside", "benzodiazepine", "beta_blocker_nonsel", "beta_blocker_sel", "muscle_relaxant"},
        "critical_classes": {"fluoroquinolone", "aminoglycoside", "macrolide"},
        "detail": "Sinir-kas iletişimini zayıflatarak ani ve ağır kas güçsüzlüğü krizine yol açabilir.",
    },
    "osteoporosis": {
        "classes": {"corticosteroid", "ppi", "tzd"},
        "drugs": {"valproic_acid", "carbamazepine", "phenytoin"},
        "detail": "Uzun süreli kullanımda kemik erimesini hızlandırıp kırık riskini artırabilir.",
    },
    "thrombosis": {
        "classes": {"antifibrinolytic", "cox2_inhibitor", "nsaid"},
        "critical_classes": {"antifibrinolytic"},
        "detail": "Daha önce pıhtı/emboli geçirmiş hastada yeni damar tıkanıklığı riskini yükseltir.",
    },
    "depression_bipolar": {
        "classes": {"corticosteroid", "beta_blocker_nonsel"},
        "drugs": {"topiramate", "levetiracetam"},
        "detail": "Ruh hali dalgalanmalarını, depresyonu veya mani belirtilerini tetikleyebilir.",
    },
    "anemia_bleeding": {
        "min_bleeding": 1,
        "detail": "Kanama eğilimi veya kansızlık zemininde mide ve iç kanama riskini belirgin şekilde artırır.",
    },
    "immunosuppression": {
        "classes": {"immunosuppressant", "dmard"},
        "drugs": {"clozapine", "metamizole"},
        "detail": "Bağışıklık hücrelerini daha fazla düşürerek ağır enfeksiyon riskini yükseltir.",
    },
}

ALLERGY_CATALOG = [
    {"id": "penicillin", "label": "Penisilin Grubu", "core": True},
    {"id": "nsaid", "label": "Ağrı Kesici / Aspirin (NSAİİ)", "core": True},
    {"id": "sulfonamide", "label": "Sülfonamid Grubu", "core": True},
    {"id": "cephalosporin", "label": "Sefalosporin Antibiyotikler", "core": True},
    {"id": "macrolide", "label": "Makrolid Antibiyotikler", "core": True},
    {"id": "opioid", "label": "Kuvvetli Ağrı Kesiciler (Opioid)", "core": True},
    {"id": "fluoroquinolone", "label": "Florokinolon Antibiyotikler", "core": False},
    {"id": "acei", "label": "Tansiyon İlacı (ACEi — Şişlik/Ödem)", "core": False},
    {"id": "statin", "label": "Kolesterol İlaçları (Statin)", "core": False},
    {"id": "antiepileptic", "label": "Sara (Epilepsi) İlaçları", "core": False},
    {"id": "tetracycline", "label": "Tetrasiklin Antibiyotikler", "core": False},
    {"id": "azole_antifungal", "label": "Mantar İlaçları (Azol)", "core": False},
    {"id": "ppi", "label": "Mide Koruyucular (PPI)", "core": False},
]
ALLERGY_TR = {item["id"]: item["label"] for item in ALLERGY_CATALOG}

LIFESTYLE_CATALOG = [
    {"id": "smoking", "label": "Sigara / Tütün Kullanımı", "core": True, "adult_only": True},
    {"id": "alcohol", "label": "Alkol Kullanımı", "core": True, "adult_only": True},
    {"id": "grapefruit", "label": "Greyfurt Suyu", "core": True, "adult_only": False},
    {"id": "st_johns_wort", "label": "Sarı Kantaron (Bitkisel Çay/Hap)", "core": True, "adult_only": False},
    {"id": "caffeine_high", "label": "Yüksek Kafein (Kahve / Enerji İçeceği)", "core": True, "adult_only": False},
    {"id": "vitamin_k_high", "label": "K Vitamini Zengin Besin / Yeşil Çay", "core": True, "adult_only": False},
    {"id": "dairy_calcium", "label": "Süt Ürünleri / Kalsiyum / Demir Takviyesi", "core": False, "adult_only": False},
    {"id": "ginkgo_garlic", "label": "Ginkgo Biloba / Sarımsak / Ginseng", "core": False, "adult_only": False},
    {"id": "licorice", "label": "Meyan Kökü", "core": False, "adult_only": False},
    {"id": "tyramine_rich", "label": "Eski Peynir / Fermente Et (Tiramin)", "core": False, "adult_only": False},
]
LIFESTYLE_TR = {item["id"]: item["label"] for item in LIFESTYLE_CATALOG}

DX_KEYWORDS = {
    "akciğer": "respiratory_failure",
    "akciger": "respiratory_failure",
    "solunum": "respiratory_failure",
    "tansiyon": "hypertension",
    "hipertansiyon": "hypertension",
    "koroner": "coronary_artery_disease",
    "uyku apnesi": "sleep_apnea",
    "glokom": "glaucoma",
    "göz tansiyon": "glaucoma",
    "prostat": "bph",
    "gut": "gout",
    "hipotiroid": "hypothyroidism",
    "hipertiroid": "hyperthyroidism",
    "myastenia": "myasthenia_gravis",
    "osteoporoz": "osteoporosis",
    "kemik erimesi": "osteoporosis",
    "tromboz": "thrombosis",
    "pıhtı": "thrombosis",
    "emboli": "thrombosis",
    "depresyon": "depression_bipolar",
    "bipolar": "depression_bipolar",
    "anemi": "anemia_bleeding",
    "kansızlık": "anemia_bleeding",
    "kanama": "anemia_bleeding",
    "astım": "asthma",
    "astim": "asthma",
    "koah": "asthma",
    "kalp yetmez": "heart_failure",
    "böbrek": "ckd",
    "bobrek": "ckd",
    "karaciğer": "cirrhosis",
    "karaciger": "cirrhosis",
    "siroz": "cirrhosis",
    "diyabet": "diabetes",
    "şeker": "diabetes",
    "seker": "diabetes",
    "ülser": "gi_bleed",
    "ulser": "gi_bleed",
    "epilepsi": "epilepsy",
    "sara": "epilepsy",
    "aritmi": "arrhythmia",
    "ritim": "arrhythmia",
    "demans": "dementia",
    "alzheimer": "dementia",
    "parkinson": "parkinson",
    "kanser": "immunosuppression",
    "bağışıklık": "immunosuppression",
}

LIFESTYLE_KEYWORDS = {
    "sigara": "smoking",
    "tütün": "smoking",
    "tutun": "smoking",
    "nikotin": "smoking",
    "alkol": "alcohol",
    "greyfurt": "grapefruit",
    "kantaron": "st_johns_wort",
    "kafein": "caffeine_high",
    "kahve": "caffeine_high",
    "enerji içece": "caffeine_high",
    "yeşil çay": "vitamin_k_high",
    "yesil cay": "vitamin_k_high",
    "ıspanak": "vitamin_k_high",
    "k vitamini": "vitamin_k_high",
    "süt": "dairy_calcium",
    "sut": "dairy_calcium",
    "kalsiyum": "dairy_calcium",
    "demir": "dairy_calcium",
    "ginkgo": "ginkgo_garlic",
    "sarımsak": "ginkgo_garlic",
    "sarimsak": "ginkgo_garlic",
    "ginseng": "ginkgo_garlic",
    "meyan": "licorice",
    "tiramin": "tyramine_rich",
    "eski peynir": "tyramine_rich",
}

ALLERGY_KEYWORDS = {
    "penisilin": "penicillin",
    "penicillin": "penicillin",
    "aspirin": "nsaid",
    "nsaii": "nsaid",
    "ağrı kesici": "nsaid",
    "sülfonamid": "sulfonamide",
    "sulfonamid": "sulfonamide",
    "sefalosporin": "cephalosporin",
    "makrolid": "macrolide",
    "opioid": "opioid",
    "florokinolon": "fluoroquinolone",
    "statin": "statin",
    "tetrasiklin": "tetracycline",
    "ppi": "ppi",
}


class DrugEntry(BaseModel):
    drug: str
    dose_mg: float = Field(..., gt=0)


class ClinicalAssessmentRequest(BaseModel):
    age_value: float = Field(65.0, gt=0)
    age_unit: str = Field("yil")
    sex: str = Field("F")
    weight_kg: float = Field(70.0, gt=0.5)
    height_cm: float = Field(168.0, gt=30)
    pregnancy_lactation: str = Field("Yok")
    serum_creatinine: float = Field(1.0, gt=0.05)
    hepatic_status: str = Field("Normal")
    potassium_meq_l: Optional[float] = 4.3
    inr_value: Optional[float] = 1.0
    baseline_qtc_ms: Optional[float] = 415.0
    diagnoses: List[str] = []
    allergies: List[str] = []
    alcohol_use: bool = False
    grapefruit_use: bool = False
    st_johns_wort_use: bool = False
    lifestyle_factors: List[str] = []
    drugs: List[DrugEntry]


def tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().replace("\u0307", "").strip()


def ascii_drug_key(text: str) -> str:
    t = text.replace("İ", "i").replace("I", "i").replace("ı", "i").lower().replace("\u0307", "").strip()
    return t.replace(" ", "_")


def convert_age_to_days(value: float, unit: str) -> int:
    unit = unit.strip().lower()
    if unit == "gun":
        days = int(round(value))
    elif unit == "ay":
        days = int(round(value * 30.4375))
    else:
        days = int(round(value * 365.25))
    return max(days, 1)


def get_age_group(age_days: int) -> str:
    y = age_days / 365.25
    if age_days <= 28:
        return "Yenidogan"
    if y < 2:
        return "Bebek"
    if y < 12:
        return "Cocuk"
    if y < 18:
        return "Ergen"
    if y < 65:
        return "Yetiskin"
    if y < 85:
        return "Geriatrik"
    if y < 100:
        return "Ileri_Yas"
    return "100+_Yas"


def compute_egfr(age_days: int, sex: str, height_cm: float, scr: float):
    age_years = age_days / 365.25
    scr = max(scr, 0.15)
    if age_years >= 18:
        kappa = 0.7 if sex == "F" else 0.9
        alpha = -0.241 if sex == "F" else -0.302
        sex_f = 1.012 if sex == "F" else 1.0
        egfr = 142 * (min(scr / kappa, 1.0) ** alpha) * (max(scr / kappa, 1.0) ** -1.200) * (0.9938 ** age_years) * sex_f
        method = "CKD-EPI 2021"
    elif age_days < 28:
        egfr = 0.33 * height_cm / scr
        method = "Schwartz (Yenidoğan)"
    elif age_years < 1:
        egfr = 0.45 * height_cm / scr
        method = "Schwartz (Bebek)"
    else:
        egfr = 0.413 * height_cm / scr
        method = "Bedside Schwartz"

    egfr = round(min(max(egfr, 5.0), 160.0), 1)
    if egfr >= 90:
        stage = "Normal Böbrek Fonksiyonu (Evre 1)"
    elif egfr >= 60:
        stage = "Hafif Azalma (Evre 2)"
    elif egfr >= 45:
        stage = "Hafif-Orta Azalma (Evre 3a)"
    elif egfr >= 30:
        stage = "Orta-Ağır Azalma (Evre 3b)"
    elif egfr >= 15:
        stage = "Ağır Böbrek Yetmezliği (Evre 4)"
    else:
        stage = "İleri Böbrek Yetmezliği (Evre 5)"
    return egfr, method, stage


def normalize_diagnoses(raw_list: List[str]):
    dx_set = set()
    custom_dx = []
    for item in raw_list:
        val = item.strip()
        if not val:
            continue
        low = tr_lower(val)
        if val in DX_TR:
            dx_set.add(val)
            continue
        matched = False
        for kw, mapped_id in DX_KEYWORDS.items():
            if kw in low:
                dx_set.add(mapped_id)
                matched = True
        if not matched:
            dx_set.add(val)
            custom_dx.append(val)
    return dx_set, custom_dx


def normalize_allergies(raw_list: List[str]):
    allergy_set = set()
    for item in raw_list:
        val = item.strip()
        if not val:
            continue
        key = ascii_drug_key(val)
        low = tr_lower(val)
        if key in ALLERGY_TR or key in drug_dict:
            allergy_set.add(key)
            continue
        matched = False
        for kw, mapped_id in ALLERGY_KEYWORDS.items():
            if kw in low:
                allergy_set.add(mapped_id)
                matched = True
        if not matched:
            allergy_set.add(key)
    return allergy_set


def normalize_lifestyle(req: ClinicalAssessmentRequest, age_years: float):
    factors = set()
    custom_lifestyle = []
    if req.alcohol_use:
        factors.add("alcohol")
    if req.grapefruit_use:
        factors.add("grapefruit")
    if req.st_johns_wort_use:
        factors.add("st_johns_wort")

    for item in req.lifestyle_factors:
        val = item.strip()
        if not val:
            continue
        low = tr_lower(val)
        if val in LIFESTYLE_TR:
            factors.add(val)
            continue
        matched = False
        for kw, mapped_id in LIFESTYLE_KEYWORDS.items():
            if kw in low:
                factors.add(mapped_id)
                matched = True
        if not matched:
            factors.add(val)
            custom_lifestyle.append(val)

    if age_years < 10:
        factors.discard("alcohol")
        factors.discard("smoking")
    return factors, custom_lifestyle


def build_plain_ai_narrative(
    final_risk: str,
    ml_pred: str,
    hard_stop: bool,
    safety_upgraded: bool,
    age_years: float,
    age_group: str,
    egfr: float,
    egfr_stage: str,
    selected_drugs: List[str],
    dx_set: set,
    custom_dx: List[str],
    lifestyle_set: set,
    custom_lifestyle: List[str],
    alerts: List[dict],
):
    drug_labels = [
        f"{d} ({DRUG_CLASS_TR.get(drug_dict[d]['drug_class'], drug_dict[d]['drug_class'])})"
        for d in selected_drugs
    ]
    dx_labels = [DX_TR.get(x, x) for x in sorted(dx_set)]
    ls_labels = [LIFESTYLE_TR.get(x, x) for x in sorted(lifestyle_set)]

    critical_alerts = [a for a in alerts if a["level"] == "critical"]
    warning_alerts = [a for a in alerts if a["level"] == "warning"]

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                "Sen bir Klinik Karar Destek Sistemi asistanısın. Tıp öğrencisi olmayan birinin bile kolayca "
                "anlayabileceği sade, net ve maddesiz 3-4 cümlelik Türkçe bir değerlendirme yaz. "
                f"Hasta: {age_years} yaş ({AGE_GROUP_TR.get(age_group, age_group)}), Böbrek Süzme Hızı (eGFR): {egfr} ({egfr_stage}). "
                f"Hastalıklar: {', '.join(dx_labels) if dx_labels else 'Yok'}. "
                f"Alışkanlık/Besin: {', '.join(ls_labels) if ls_labels else 'Yok'}. "
                f"İlaçlar: {', '.join(drug_labels)}. "
                f"Sistem Sonucu: {RISK_TR[final_risk]} Risk (ML Tahmini: {RISK_TR[ml_pred]}, Güvenlik Engeli: {'Var' if hard_stop else 'Yok'}). "
                f"Tespit Edilen Uyarılar: {', '.join(a['title'] for a in alerts[:6]) if alerts else 'Yok'}. "
                "Sonucun neden bu seviyede çıktığını, özellikle varsa serbest girilen hastalık/alışkanlıkların "
                "bu ilaçlarla olası etkisini ve hekim/eczacının neye dikkat etmesi gerektiğini sade dille özetle."
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            if resp and getattr(resp, "text", None):
                return {
                    "source": "Gemini Yapay Zeka + Hibrit ML Modeli",
                    "text": resp.text.strip(),
                }
        except Exception:
            pass

    parts = []
    if final_risk == "High":
        if hard_stop:
            parts.append(
                f"Klinik güvenlik kalkanı (Katman 1) bu reçete için YÜKSEK RİSK ve doğrudan güvenlik engeli belirledi"
                + (f" (makine öğrenmesi tahmini {RISK_TR[ml_pred]} olsa da kritik klinik bulgu nedeniyle risk yükseltildi)." if safety_upgraded else ".")
            )
        else:
            parts.append(
                f"Makine öğrenmesi modeli, girilen {len(selected_drugs)} ilacın ve hasta profilinin oluşturduğu toplam klinik yükü değerlendirerek YÜKSEK RİSK sonucunu üretti."
            )
    elif final_risk == "Moderate":
        if safety_upgraded:
            parts.append(
                f"Klinik kural motoru orta düzey bir dikkat/takip uyarısı saptadığı için genel risk seviyesi ORTA RİSK olarak belirlendi."
            )
        else:
            parts.append(
                f"Sistem bu reçete için ORTA RİSK öngördü. İlaçların bir arada kullanımı acil bir yasak oluşturmasa da yan etki veya etkinlik kaybı açısından dikkat gerektiriyor."
            )
    else:
        parts.append(
            f"Bu hasta profili ve seçilen ilaçlar ({', '.join(selected_drugs)}) için önemli bir çakışma veya doz aşımı saptanmadı; sistem DÜŞÜK RİSK sonucunu verdi."
        )

    if critical_alerts:
        top_titles = "; ".join(a["title"] for a in critical_alerts[:2])
        parts.append(f"Kritik bulgular: {top_titles}.")
    elif warning_alerts:
        top_titles = "; ".join(a["title"] for a in warning_alerts[:2])
        parts.append(f"Dikkat edilmesi gereken bulgular: {top_titles}.")

    if egfr < 60:
        parts.append(
            f"Hastanın böbrek süzme hızı (eGFR: {egfr}) düşük olduğu için böbrekten atılan ilaçların vücutta birikme ihtimali hesaba katıldı."
        )

    if custom_dx or custom_lifestyle:
        custom_items = ", ".join(custom_dx + custom_lifestyle)
        parts.append(
            f"Ek olarak girilen '{custom_items}' bilgisi hasta profiline işlendi; katalog dışı özel durumlar için hekim değerlendirmesi önerilir."
        )

    if final_risk == "High":
        parts.append("Öneri: Bu tedaviye başlanmadan önce hekim veya eczacı alternatif ilaç ya da doz değişikliği yapmalıdır.")
    elif final_risk == "Moderate":
        parts.append("Öneri: Gerekirse doz ayarı yapılmalı ve hasta olası yan etkiler yönünden yakından izlenmelidir.")
    else:
        parts.append("Öneri: Standart tedavi ve rutin takip uygundur.")

    return {
        "source": "Hibrit ML + Klinik Yorumlama Motoru",
        "text": " ".join(parts),
    }


@app.get("/")
def serve_ui():
    return FileResponse(BASE_DIR / "api" / "index.html")


@app.get("/catalog")
def get_catalog():
    drugs_out = []
    for _, row in df_drugs.sort_values("drug").iterrows():
        d_cls = row["drug_class"]
        drugs_out.append({
            "drug": row["drug"],
            "atc_class": row["atc_class"],
            "drug_class": d_cls,
            "drug_class_tr": DRUG_CLASS_TR.get(d_cls, d_cls),
            "adult_max_mg": float(row["adult_max_mg"]),
            "ped_max_mg_kg": float(row["ped_max_mg_kg"]),
            "nti": int(row["nti"]),
        })
    return {
        "drugs": drugs_out,
        "diagnoses": DX_CATALOG,
        "allergies": ALLERGY_CATALOG,
        "lifestyle": LIFESTYLE_CATALOG,
    }


@app.post("/predict")
def predict_clinical_risk(req: ClinicalAssessmentRequest):
    if not req.drugs or len(req.drugs) < 1:
        raise HTTPException(status_code=400, detail="En az 1 ilaç eklemelisiniz.")

    selected_drugs = []
    doses = []
    for item in req.drugs:
        d_name = ascii_drug_key(item.drug)
        if d_name not in drug_dict:
            raise HTTPException(status_code=400, detail=f"Bilinmeyen etken madde: {item.drug}")
        selected_drugs.append(d_name)
        doses.append(float(item.dose_mg))

    age_days = convert_age_to_days(req.age_value, req.age_unit)
    age_years = round(age_days / 365.25, 2)
    age_group = get_age_group(age_days)
    bsa_m2 = round(math.sqrt((req.height_cm * req.weight_kg) / 3600.0), 2)
    egfr, egfr_method, egfr_stage = compute_egfr(age_days, req.sex, req.height_cm, req.serum_creatinine)

    # Gebelik/Emzirme klinik güvenlik sınırı: yalnızca 12-55 yaş arası kadınlarda geçerlidir
    preg_status = "Yok" if (req.sex == "M" or age_years < 12 or age_years > 55) else req.pregnancy_lactation

    potassium = float(req.potassium_meq_l) if req.potassium_meq_l is not None else 4.3
    inr = float(req.inr_value) if req.inr_value is not None else 1.0
    qtc = float(req.baseline_qtc_ms) if req.baseline_qtc_ms is not None else 415.0

    dx_set, custom_dx = normalize_diagnoses(req.diagnoses)
    if egfr < 45:
        dx_set.add("ckd")
    if req.hepatic_status in {"Child_Pugh_B", "Child_Pugh_C"}:
        dx_set.add("cirrhosis")

    allergy_set = normalize_allergies(req.allergies)
    lifestyle_set, custom_lifestyle = normalize_lifestyle(req, age_years)

    alcohol_active = "alcohol" in lifestyle_set
    grapefruit_active = "grapefruit" in lifestyle_set
    sjw_active = "st_johns_wort" in lifestyle_set
    smoking_active = "smoking" in lifestyle_set
    caffeine_active = "caffeine_high" in lifestyle_set
    vit_k_active = "vitamin_k_high" in lifestyle_set
    dairy_active = "dairy_calcium" in lifestyle_set
    ginkgo_active = "ginkgo_garlic" in lifestyle_set
    licorice_active = "licorice" in lifestyle_set
    tyramine_active = "tyramine_rich" in lifestyle_set

    alerts = []
    ddi_major = 0
    ddi_mod = 0
    cyp_conflict = 0
    pgp_conflict = 0
    duplication = 0
    nti_affected = 0
    hard_stop = 0

    # Aynı etken maddelerin toplam günlük dozunu hesapla (ör. 1200 + 1200 = 2400 mg)
    cumulative_doses = {}
    for d, dose in zip(selected_drugs, doses):
        cumulative_doses[d] = cumulative_doses.get(d, 0.0) + dose

    seen_same_drug = set()
    for d1, d2 in combinations(selected_drugs, 2):
        if d1 == d2:
            duplication += 1
            hard_stop = 1
            if d1 not in seen_same_drug:
                seen_same_drug.add(d1)
                alerts.append({
                    "level": "critical",
                    "title": f"Aynı İlaç Tekrarı: {d1.upper()}",
                    "detail": f"Aynı etken madde reçetede birden fazla kez yer alıyor (Toplam: {round(cumulative_doses[d1], 2)} mg/gün); kümülatif doz aşımı riski vardır.",
                })
            continue

        key = tuple(sorted((d1, d2)))
        if key in ddi_lookup:
            sev, mech = ddi_lookup[key]
            if sev == "Major":
                ddi_major += 1
                hard_stop = 1
                if drug_dict[d1]["nti"] or drug_dict[d2]["nti"]:
                    nti_affected = 1
                alerts.append({
                    "level": "critical",
                    "title": f"Ciddi İlaç Çakışması: {d1.upper()} + {d2.upper()}",
                    "detail": mech,
                })
            else:
                ddi_mod += 1
                alerts.append({
                    "level": "warning",
                    "title": f"Orta Düzey İlaç Çakışması: {d1.upper()} + {d2.upper()}",
                    "detail": mech,
                })

        info1, info2 = drug_dict[d1], drug_dict[d2]
        if info1["drug_class"] == info2["drug_class"]:
            duplication += 1
            cls_tr = DRUG_CLASS_TR.get(info1["drug_class"], info1["drug_class"])
            alerts.append({
                "level": "warning",
                "title": f"Aynı Gruptan İki İlaç ({cls_tr}): {d1} + {d2}",
                "detail": "Aynı etki grubundan iki farklı ilaç birlikte kullanılıyor; gereksiz yan etki riski artar.",
            })

        s1 = set(str(info1["cyp_sub"]).split("|")) - {""}
        s2 = set(str(info2["cyp_sub"]).split("|")) - {""}
        mod1 = (set(str(info1["cyp_inh"]).split("|")) | set(str(info1["cyp_ind"]).split("|"))) - {""}
        mod2 = (set(str(info2["cyp_inh"]).split("|")) | set(str(info2["cyp_ind"]).split("|"))) - {""}
        if (s1 & mod2) or (s2 & mod1):
            cyp_conflict += 1
            if (s1 & mod2 and info1["nti"]) or (s2 & mod1 and info2["nti"]):
                nti_affected = 1
        if (info1["pgp_role"] == "sub" and info2["pgp_role"] == "inh") or (info2["pgp_role"] == "sub" and info1["pgp_role"] == "inh"):
            pgp_conflict = 1
            if info1["nti"] or info2["nti"]:
                nti_affected = 1

    unique_drugs = list(dict.fromkeys(selected_drugs))
    classes = {drug_dict[d]["drug_class"] for d in unique_drugs}
    has_rasi = bool(classes & {"acei", "arb", "arni"})
    has_diuretic = bool(classes & {"loop_diuretic", "thiazide_diuretic", "k_sparing_diuretic"})
    has_nsaid = bool(classes & {"nsaid", "cox2_inhibitor"})
    triple_whammy = int(has_rasi and has_diuretic and has_nsaid)
    if triple_whammy:
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": "Böbreğe Üçlü Darbe (Triple Whammy)",
            "detail": "Tansiyon ilacı (ACEi/ARB) + idrar söktürücü + ağrı kesici (NSAİİ) üçlüsü bir arada böbrek kan akışını bozarak ani böbrek hasarına yol açabilir.",
        })

    acb_score = sum(int(drug_dict[d]["acb"]) for d in unique_drugs)
    if acb_score >= 3:
        alerts.append({
            "level": "warning",
            "title": f"Yüksek Zihin / Düşme Yükü (ACB Skoru: {acb_score})",
            "detail": "Bu ilaçların toplam etkisi özellikle ileri yaşta sersemlik, unutkanlık, kafa karışıklığı ve düşme riskini artırır.",
        })

    qt_drugs = sum(1 for d in unique_drugs if int(drug_dict[d]["qt_risk"]) >= 1)
    serotonergic_cnt = sum(int(drug_dict[d]["serotonergic"]) for d in unique_drugs) + int(sjw_active)
    cns_dep_cnt = sum(int(drug_dict[d]["cns_dep"]) for d in unique_drugs) + int(alcohol_active)
    bleeding_cnt = sum(int(drug_dict[d]["bleeding"]) for d in unique_drugs)

    if serotonergic_cnt >= 2:
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Serotonin Fazlalığı Riski ({serotonergic_cnt} Ajan)",
            "detail": "Birden fazla serotonin artıran ilaç/bitkisel ürün bir arada; titreme, huzursuzluk, ateş ve çarpıntı açısından ciddi risk taşır.",
        })
    if cns_dep_cnt >= 2:
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Ağır Uyku Hali ve Solunum Baskılanması ({cns_dep_cnt} Ajan)",
            "detail": "Kuvvetli ağrı kesici, sakinleştirici veya alkol birlikteliği aşırı uyku hali ve tehlikeli solunum yavaşlamasına yol açabilir.",
        })

    tisdale = 0
    if age_years >= 68:
        tisdale += 1
    if req.sex == "F":
        tisdale += 1
    if "loop_diuretic" in classes:
        tisdale += 1
    if potassium <= 3.5:
        tisdale += 2
    if qtc >= 450:
        tisdale += 2
    if "heart_failure" in dx_set:
        tisdale += 3
    if qt_drugs == 1:
        tisdale += 3
    elif qt_drugs >= 2:
        tisdale += 6

    # Kritik Laboratuvar ve EKG Güvenlik Kontrolleri
    if qtc >= 500:
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Tehlikeli EKG QTc Uzaması ({int(qtc)} ms)",
            "detail": "Bazal QTc ≥ 500 ms kalp ritim bozukluğu (Torsades de Pointes) açısından acil risktir; QT uzatan ilaçlar kesinlikle verilmemelidir.",
        })
    elif tisdale >= 11 or (qt_drugs >= 2 and qtc >= 450):
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Yüksek Kalp Ritmi Bozukluğu Riski (Tisdale QTc: {tisdale} puan)",
            "detail": "Çoklu QT uzatan ilaç yükü ve uzun EKG QTc değeri nedeniyle ciddi kalp ritim bozukluğu riski vardır; acil EKG ve elektrolit takibi gerekir.",
        })
    elif qt_drugs >= 2:
        alerts.append({
            "level": "warning",
            "title": f"Çoklu QT Uzatan İlaç Kullanımı ({qt_drugs} İlaç)",
            "detail": "Kalp elektrik iletimini etkileyen birden fazla ilaç birlikte kullanılıyor; çarpıntı ve EKG takibi önerilir.",
        })

    if inr >= 4.5 or (inr >= 3.5 and bleeding_cnt >= 1):
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Kritik Yüksek INR / Kanama Acili (INR: {inr})",
            "detail": "Pıhtılaşma süresi (INR) tehlikeli düzeyde yüksek; kan sulandırıcı veya kanama riskli ilaçlarla iç kanama riski çok yüksektir.",
        })
    elif inr >= 3.0 and bleeding_cnt >= 1:
        alerts.append({
            "level": "warning",
            "title": f"Yüksek INR ile Kanama Riski (INR: {inr})",
            "detail": "INR değeri yükselmiş durumda; kan sulandırıcı/ağrı kesici dozu yeniden değerlendirilmelidir.",
        })

    has_k_raising = bool(classes & {"acei", "arb", "arni", "k_sparing_diuretic", "nsaid", "sulfonamide_abx"})
    if potassium >= 5.5:
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Kritik Yüksek Potasyum / Hiperkalemi (K⁺: {potassium} mEq/L)",
            "detail": "Kan potasyumu tehlikeli düzeyde yüksek; kalp durması riski nedeniyle potasyum artıran ilaçlar (ACEi/ARB/Spironolakton/NSAİİ) derhal gözden geçirilmelidir.",
        })
    elif potassium > 5.0 and has_k_raising:
        alerts.append({
            "level": "warning",
            "title": f"Yüksek Potasyum Eğilimi (K⁺: {potassium} mEq/L)",
            "detail": "Potasyum yükselme sınırında ve potasyum tutan ilaç kullanılıyor; yakın kan testi takibi gerekir.",
        })
    elif potassium <= 3.0:
        hard_stop = 1
        alerts.append({
            "level": "critical",
            "title": f"Kritik Düşük Potasyum / Hipokalemi (K⁺: {potassium} mEq/L)",
            "detail": "Düşük potasyum özellikle digoksin ve QT uzatan ilaçlarla ölümcül kalp ritim bozukluğu riskini artırır.",
        })
    elif potassium <= 3.5 and ("digoxin" in unique_drugs or qt_drugs >= 1):
        alerts.append({
            "level": "warning",
            "title": f"Düşük Potasyum ile Kalp İlacı Riski (K⁺: {potassium} mEq/L)",
            "detail": "Düşük potasyum digoksin zehirlenmesi ve EKG ritim bozukluğu riskini yükseltir.",
        })

    ddsi_conflict = 0
    allergy_conflict = 0
    pediatric_contra = 0
    geriatric_beers = 0
    pregnancy_contra = 0
    renal_risk_drugs = 0
    hepatic_risk_drugs = 0
    food_herbal_conflict = 0
    max_dose_ratio = 0.0

    for d in unique_drugs:
        dose = cumulative_doses[d]
        info = drug_dict[d]
        d_class = info["drug_class"]

        if age_years < 18 and req.weight_kg < 40:
            ref_max = min(float(info["ped_max_mg_kg"]) * req.weight_kg, float(info["adult_max_mg"]))
        else:
            ref_max = float(info["adult_max_mg"])
        ratio = dose / max(ref_max, 0.001)
        max_dose_ratio = max(max_dose_ratio, ratio)

        if ratio > 1.25:
            hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"Tehlikeli Doz Aşımı: {d.upper()}",
                "detail": f"Toplam günlük doz ({round(dose, 2)} mg), bu hasta için önerilen en yüksek güvenli dozu ({round(ref_max, 2)} mg) %{round((ratio - 1)*100, 1)} aşıyor; zehirlenme riski vardır.",
            })
        elif ratio > 1.0:
            alerts.append({
                "level": "warning",
                "title": f"Günlük Maksimum Doz Aşımı: {d.upper()}",
                "detail": f"Toplam günlük doz ({round(dose, 2)} mg), önerilen üst sınırı ({round(ref_max, 2)} mg) %{round((ratio - 1)*100, 1)} aşıyor; doz azaltımı önerilir.",
            })

        # 1) Temel hastalık kontrolü
        d_contras = set(str(info["disease_contra"]).split("|")) - {""}
        matched_dx = d_contras & dx_set
        if matched_dx:
            ddsi_conflict += len(matched_dx)
            tr_dx_names = ", ".join(DX_TR.get(x, x) for x in sorted(matched_dx))
            if d == "paracetamol" and req.hepatic_status == "Child_Pugh_C" and dose >= 2500:
                hard_stop = 1
                alerts.append({
                    "level": "critical",
                    "title": "KRİTİK — Ağır Karaciğer Yetmezliğinde Yüksek Doz Parasetamol",
                    "detail": f"Child-Pugh C karaciğer yetmezliğinde günlük {round(dose, 1)} mg parasetamol ağır karaciğer hasarına (hepatotoksisite) yol açabilir.",
                })
            else:
                alerts.append({
                    "level": "warning",
                    "title": f"İlaç-Hastalık Uyuşmazlığı: {d.upper()}",
                    "detail": f"Hastanın mevcut tanıları ({tr_dx_names}) nedeniyle bu ilacın kullanımı risklidir veya yakın takip ister.",
                })

        # 2) Genişletilmiş kronik hastalıklar kontrolü
        for dx_id, rule in EXTRA_DX_RULES.items():
            if dx_id not in dx_set:
                continue
            hit = (
                (d_class in rule.get("classes", set()))
                or (d in rule.get("drugs", set()))
                or ("min_acb" in rule and int(info["acb"]) >= rule["min_acb"])
                or ("min_bleeding" in rule and int(info["bleeding"]) >= rule["min_bleeding"])
            )
            if hit:
                ddsi_conflict += 1
                is_crit = d_class in rule.get("critical_classes", set())
                if is_crit:
                    hard_stop = 1
                alerts.append({
                    "level": "critical" if is_crit else "warning",
                    "title": f"{'KRİTİK ' if is_crit else ''}Hastalık Uyarısı ({DX_TR[dx_id]}): {d.upper()}",
                    "detail": rule["detail"],
                })

        # 3) Alerji kontrolü (Grup + Sınıf + Doğrudan etken madde)
        matched_allergy_reason = None
        if info["allergy_group"] and info["allergy_group"] in allergy_set:
            matched_allergy_reason = ALLERGY_TR.get(info["allergy_group"], info["allergy_group"])
        elif d_class in allergy_set:
            matched_allergy_reason = ALLERGY_TR.get(d_class, d_class)
        elif d in allergy_set:
            matched_allergy_reason = f"{d.upper()} (Doğrudan İlaç Alerjisi)"

        if matched_allergy_reason:
            allergy_conflict = 1
            hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"YASAKLI — İlaç Alerjisi: {d.upper()}",
                "detail": f"Hastanın kayıtlı '{matched_allergy_reason}' alerjisi nedeniyle ciddi alerjik reaksiyon riski vardır.",
            })

        # 4) Çocuk yaş sınırı — tüm pediatrik kontrendike ilaçlar güvenlik engeli üretir
        if age_years < float(info["min_age_years"]):
            pediatric_contra = 1
            hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"Çocuk Yaş Sınırı Uyarısı: {d.upper()}",
                "detail": f"Bu ilaç {info['min_age_years']} yaşından küçük hastalarda güvenli değildir ve kullanılmamalıdır.",
            })

        # 5) Gebelik / Emzirme — tüm gebelik kontrendike ilaçlar güvenlik engeli üretir
        if preg_status != "Yok" and int(info["preg_contra"]) == 1:
            pregnancy_contra = 1
            hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"{preg_status} Dönemi Riski: {d.upper()}",
                "detail": f"{preg_status} döneminde bebeğe zarar verme riski nedeniyle bu ilaçtan kesinlikle kaçınılmalıdır.",
            })

        if age_years >= 65 and int(info["beers_risk"]) == 1:
            geriatric_beers += 1

        if int(info["renal_elim"]) == 1 and egfr < 45:
            renal_risk_drugs += 1
            if d == "metformin" and egfr < 30:
                hard_stop = 1
                alerts.append({
                    "level": "critical",
                    "title": "YASAKLI — Ağır Böbrek Yetmezliğinde Metformin",
                    "detail": f"Böbrek süzme hızı ({egfr}) 30'un altında olduğu için kanda asit birikimi (laktik asidoz) riski nedeniyle metformin verilmemelidir.",
                })
            else:
                alerts.append({
                    "level": "warning",
                    "title": f"Böbrek Fonksiyonuna Göre Doz Ayarı: {d.upper()}",
                    "detail": f"Böbrek süzme hızı ({egfr}) düşük olduğundan böbrekten atılan bu ilaç vücutta birikebilir; doz düşürülmelidir.",
                })

        if int(info["hepatic_elim"]) == 1 and req.hepatic_status in {"Child_Pugh_B", "Child_Pugh_C"}:
            hepatic_risk_drugs += 1
            alerts.append({
                "level": "warning",
                "title": f"Karaciğer Yetmezliği Uyarısı: {d.upper()}",
                "detail": f"{req.hepatic_status} düzeyinde karaciğer bu ilacı yeterince temizleyemez; yan etki riski artar.",
            })

        # 6) Besin, Bitkisel & Yaşam Tarzı Etkileşimleri
        cyp_subs = str(info["cyp_sub"])
        if grapefruit_active and "3A4" in cyp_subs:
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Greyfurt Suyu Etkileşimi: {d.upper()}",
                "detail": "Greyfurt suyu ilacın bağırsakta parçalanmasını engelleyerek kandaki seviyesini tehlikeli düzeyde yükseltebilir.",
            })
        if sjw_active and ("3A4" in cyp_subs or "2C9" in cyp_subs or int(info["serotonergic"])):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Sarı Kantaron Etkileşimi: {d.upper()}",
                "detail": "Sarı kantaron bu ilacın etkisini ciddi şekilde düşürebilir veya serotonin fazlalığına yol açabilir.",
            })
        if alcohol_active and (int(info["cns_dep"]) or d in {"paracetamol", "metformin", "warfarin", "metronidazole"}):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Alkol Etkileşimi: {d.upper()}",
                "detail": "Alkol ile birlikte alındığında karaciğer hasarı, kanama, şiddetli bulantı veya ağır uyku hali riski artar.",
            })
        if smoking_active:
            if "1A2" in cyp_subs:
                food_herbal_conflict += 1
                cyp_conflict += 1
                alerts.append({
                    "level": "warning",
                    "title": f"Sigara / Tütün Etkileşimi: {d.upper()}",
                    "detail": "Sigara dumanı karaciğerdeki parçalanmayı hızlandırarak (CYP1A2) bu ilacın etkisini azaltır; sigara aniden bırakılırsa ilaç kanda birikebilir.",
                })
            elif d_class in {"cox2_inhibitor", "ergot"}:
                food_herbal_conflict += 1
                alerts.append({
                    "level": "warning",
                    "title": f"Sigara ile Kalp-Damar Riski: {d.upper()}",
                    "detail": "Sigara kullanımı ile birlikte damar büzüşmesi ve kalp-damar / pıhtı riski artar.",
                })
        if caffeine_active and d in {"theophylline", "ciprofloxacin", "clozapine", "tizanidine", "lithium", "salbutamol"}:
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Yüksek Kafein Etkileşimi: {d.upper()}",
                "detail": "Aşırı kahve/enerji içeceği bu ilaçla çarpıntı, titreme, uykusuzluk veya ilaç birikimi riskini artırabilir.",
            })
        if vit_k_active and d == "warfarin":
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": "K Vitamini / Yeşil Çay Etkileşimi: WARFARIN",
                "detail": "Bol yeşil yapraklı sebze veya yeşil çay tüketimi warfarinin kan sulandırıcı etkisini azaltabilir.",
            })
        if dairy_active and (d_class in {"fluoroquinolone", "tetracycline"} or d == "levothyroxine"):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Süt / Kalsiyum / Demir Emilim Engeli: {d.upper()}",
                "detail": "Süt ürünleri, kalsiyum veya demir hapları bu ilaca bağlanarak emilimini düşürür; en az 2–4 saat arayla alınmalıdır.",
            })
        if ginkgo_active and int(info["bleeding"]) >= 1:
            food_herbal_conflict += 1
            bleeding_cnt += 1
            alerts.append({
                "level": "warning",
                "title": f"Bitkisel Kanama Riski (Ginkgo / Sarımsak / Ginseng): {d.upper()}",
                "detail": "Bu bitkisel takviyeler kanı ekstra incelterek morarma veya mide kanaması riskini artırır.",
            })
        if licorice_active and (d == "digoxin" or d_class in {"loop_diuretic", "thiazide_diuretic", "k_sparing_diuretic", "acei", "arb"}):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Meyan Kökü Etkileşimi: {d.upper()}",
                "detail": "Meyan kökü potasyumu düşürüp su tutulumu yaparak kalp ritim bozukluğu veya tansiyon yükselmesine yol açabilir.",
            })
        if tyramine_active and d in {"linezolid", "rasagiline", "isoniazid"}:
            food_herbal_conflict += 1
            hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"Eski Peynir / Tiramin Tansiyon Krizi Riski: {d.upper()}",
                "detail": "Bu ilaçla birlikte eski peynir veya fermente et tüketimi ani ve tehlikeli tansiyon fırlamasına yol açabilir.",
            })

    if ("meropenem" in unique_drugs and "valproic_acid" in unique_drugs) or ("simvastatin" in unique_drugs and "clarithromycin" in unique_drugs):
        hard_stop = 1

    if age_years >= 80 and req.serum_creatinine <= 0.8 and req.weight_kg < 55:
        alerts.append({
            "level": "info",
            "title": "İleri Yaş Kas Kaybı (Sarkopeni) Notu",
            "detail": "80 yaş üstü ve zayıf hastalarda kreatinin normal görünse bile böbrek süzme hızı gerçekte daha düşük olabilir.",
        })

    level_order = {"critical": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda x: level_order.get(x["level"], 3))

    has_critical_alert = any(a["level"] == "critical" for a in alerts)
    has_warning_alert = any(a["level"] == "warning" for a in alerts)
    if has_critical_alert:
        hard_stop = 1

    row_features = {
        "age_days": age_days,
        "age_years": age_years,
        "age_group": age_group,
        "sex": req.sex,
        "weight_kg": req.weight_kg,
        "height_cm": req.height_cm,
        "bsa_m2": bsa_m2,
        "pregnancy_lactation": preg_status,
        "serum_creatinine": req.serum_creatinine,
        "egfr": egfr,
        "hepatic_status": req.hepatic_status,
        "potassium_meq_l": potassium,
        "inr_value": inr,
        "baseline_qtc_ms": qtc,
        "num_diagnoses": len(dx_set),
        "alcohol_use": int(alcohol_active),
        "grapefruit_use": int(grapefruit_active),
        "st_johns_wort_use": int(sjw_active),
        "num_drugs": len(selected_drugs),
        "ddi_major_count": ddi_major,
        "ddi_moderate_count": ddi_mod,
        "ddsi_conflict_count": ddsi_conflict,
        "allergy_conflict_flag": allergy_conflict,
        "duplication_count": duplication,
        "cyp_conflict_count": cyp_conflict,
        "pgp_conflict_flag": pgp_conflict,
        "nti_affected_flag": nti_affected,
        "triple_whammy_flag": triple_whammy,
        "acb_total_score": acb_score,
        "tisdale_qt_score": tisdale,
        "serotonergic_count": serotonergic_cnt,
        "cns_depressant_count": cns_dep_cnt,
        "bleeding_load_score": bleeding_cnt,
        "max_dose_ratio": round(max_dose_ratio, 3),
        "pediatric_contra_flag": pediatric_contra,
        "geriatric_beers_count": geriatric_beers,
        "pregnancy_contra_flag": pregnancy_contra,
        "renal_risk_drug_count": renal_risk_drugs,
        "hepatic_risk_drug_count": hepatic_risk_drugs,
        "food_herbal_conflict_count": food_herbal_conflict,
        "hard_stop_flag": hard_stop,
    }

    for dx in DIAGNOSES_LIST:
        if dx == "asthma" and "respiratory_failure" in dx_set:
            row_features[f"dx_{dx}"] = 1
        else:
            row_features[f"dx_{dx}"] = int(dx in dx_set)
    for al in ALLERGIES_LIST:
        row_features[f"allergy_{al}"] = int(al in allergy_set)

    df_infer = pd.DataFrame([row_features])[feature_columns]
    ml_pred = str(pipeline.predict(df_infer)[0])
    ml_probs = pipeline.predict_proba(df_infer)[0]
    classes_order = list(pipeline.classes_)
    prob_map = {cls: round(float(p) * 100, 2) for cls, p in zip(classes_order, ml_probs)}

    # Katman 1 Güvenlik Kalkanı (Sistematik Tutarlılık)
    if hard_stop == 1 or has_critical_alert:
        final_risk = "High"
    elif has_warning_alert and RISK_RANK[ml_pred] < RISK_RANK["Moderate"]:
        final_risk = "Moderate"
    else:
        final_risk = ml_pred

    safety_upgraded = RISK_RANK[final_risk] > RISK_RANK[ml_pred]

    ai_explanation = build_plain_ai_narrative(
        final_risk=final_risk,
        ml_pred=ml_pred,
        hard_stop=bool(hard_stop),
        safety_upgraded=safety_upgraded,
        age_years=age_years,
        age_group=age_group,
        egfr=egfr,
        egfr_stage=egfr_stage,
        selected_drugs=unique_drugs,
        dx_set=dx_set,
        custom_dx=custom_dx,
        lifestyle_set=lifestyle_set,
        custom_lifestyle=custom_lifestyle,
        alerts=alerts,
    )

    return {
        "final_risk_en": final_risk,
        "final_risk_tr": RISK_TR[final_risk],
        "ml_pred_en": ml_pred,
        "ml_pred_tr": RISK_TR[ml_pred],
        "hard_stop": bool(hard_stop),
        "summary": RISK_SUMMARY[final_risk],
        "ai_explanation": ai_explanation,
        "probabilities": {
            "Düşük (Low)": prob_map.get("Low", 0.0),
            "Orta (Moderate)": prob_map.get("Moderate", 0.0),
            "Yüksek (High)": prob_map.get("High", 0.0),
        },
        "metrics": {
            "age_years": age_years,
            "age_group": age_group,
            "age_group_tr": AGE_GROUP_TR.get(age_group, age_group),
            "egfr": egfr,
            "egfr_method": egfr_method,
            "egfr_stage": egfr_stage,
            "bsa_m2": bsa_m2,
            "tisdale_qt_score": tisdale,
            "acb_total_score": acb_score,
            "max_dose_ratio": round(max_dose_ratio, 2),
            "ddi_major_count": ddi_major,
            "ddi_moderate_count": ddi_mod,
        },
        "alerts": alerts,
    }