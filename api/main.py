import math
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
    description="İki katmanlı hibrit klinik karar destek sistemi (Farmakoloji Bilgi Motoru + Makine Öğrenmesi)",
    version="2.1.0",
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
RISK_SUMMARY = {
    "Low": "Düşük klinik etkileşim riski. Mevcut hasta profili ve ilaç kombinasyonu için standart takip yeterlidir.",
    "Moderate": "Orta düzey klinik etkileşim riski. Doz ayarı, alternatif etken madde veya yakın klinik/laboratuvar takibi önerilir.",
    "High": "Yüksek klinik etkileşim riski! Ciddi advers olay veya kontrendikasyon olasılığı nedeniyle hekim/eczacı müdahalesi gereklidir.",
}

DX_TR = {
    "heart_failure": "Kalp Yetmezliği",
    "asthma": "Astım / KOAH",
    "gi_bleed": "GİS Kanama / Ülser",
    "epilepsy": "Epilepsi",
    "diabetes": "Diyabet",
    "arrhythmia": "Aritmi / Uzun QT",
    "ckd": "Kronik Böbrek Hastalığı",
    "cirrhosis": "Siroz / Karaciğer Yetmezliği",
    "dementia": "Demans",
    "parkinson": "Parkinson",
}

ALLERGY_TR = {
    "penicillin": "Penisilin",
    "nsaid": "NSAİİ (COX-1)",
    "sulfonamide": "Sülfonamid",
    "cephalosporin": "Sefalosporin",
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
    drugs: List[DrugEntry]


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
        stage = "Evre 1 (Normal)"
    elif egfr >= 60:
        stage = "Evre 2 (Hafif Azalma)"
    elif egfr >= 45:
        stage = "Evre 3a (Hafif-Orta)"
    elif egfr >= 30:
        stage = "Evre 3b (Orta-Ağır)"
    elif egfr >= 15:
        stage = "Evre 4 (Ağır Azalma)"
    else:
        stage = "Evre 5 (Böbrek Yetmezliği)"
    return egfr, method, stage


@app.get("/")
def serve_ui():
    return FileResponse(BASE_DIR / "api" / "index.html")


@app.get("/catalog")
def get_catalog():
    drugs_out = []
    for _, row in df_drugs.sort_values("drug").iterrows():
        drugs_out.append({
            "drug": row["drug"],
            "atc_class": row["atc_class"],
            "drug_class": row["drug_class"],
            "adult_max_mg": float(row["adult_max_mg"]),
            "ped_max_mg_kg": float(row["ped_max_mg_kg"]),
            "nti": int(row["nti"]),
        })
    return {"drugs": drugs_out}


@app.post("/predict")
def predict_clinical_risk(req: ClinicalAssessmentRequest):
    if not req.drugs or len(req.drugs) < 1:
        raise HTTPException(status_code=400, detail="En az 1 ilaç eklemelisiniz.")

    selected_drugs = []
    doses = []
    for item in req.drugs:
        d_name = item.drug.strip().lower().replace(" ", "_")
        if d_name not in drug_dict:
            raise HTTPException(status_code=400, detail=f"Bilinmeyen etken madde: {item.drug}")
        selected_drugs.append(d_name)
        doses.append(float(item.dose_mg))

    age_days = convert_age_to_days(req.age_value, req.age_unit)
    age_years = round(age_days / 365.25, 2)
    age_group = get_age_group(age_days)
    bsa_m2 = round(math.sqrt((req.height_cm * req.weight_kg) / 3600.0), 2)
    egfr, egfr_method, egfr_stage = compute_egfr(age_days, req.sex, req.height_cm, req.serum_creatinine)
    preg_status = "Yok" if req.sex == "M" else req.pregnancy_lactation

    potassium = float(req.potassium_meq_l) if req.potassium_meq_l is not None else 4.3
    inr = float(req.inr_value) if req.inr_value is not None else 1.0
    qtc = float(req.baseline_qtc_ms) if req.baseline_qtc_ms is not None else 415.0

    dx_set = set(req.diagnoses)
    if egfr < 45:
        dx_set.add("ckd")
    if req.hepatic_status in {"Child_Pugh_B", "Child_Pugh_C"}:
        dx_set.add("cirrhosis")
    allergy_set = set(req.allergies)

    alerts = []
    ddi_major = 0
    ddi_mod = 0
    cyp_conflict = 0
    pgp_conflict = 0
    duplication = 0
    nti_affected = 0
    hard_stop = 0

    for d1, d2 in combinations(selected_drugs, 2):
        if d1 == d2:
            duplication += 1
            alerts.append({
                "level": "critical",
                "title": f"Aynı Etken Madde Tekrarı: {d1.upper()}",
                "detail": "Aynı etken madde reçetede birden fazla kez yer alıyor; kümülatif doz aşımı riski.",
            })
            continue

        key = tuple(sorted((d1, d2)))
        if key in ddi_lookup:
            sev, mech = ddi_lookup[key]
            if sev == "Major":
                ddi_major += 1
                if drug_dict[d1]["nti"] or drug_dict[d2]["nti"]:
                    nti_affected = 1
                alerts.append({
                    "level": "critical",
                    "title": f"Majör İlaç Etkileşimi: {d1.upper()} + {d2.upper()}",
                    "detail": mech,
                })
            else:
                ddi_mod += 1
                alerts.append({
                    "level": "warning",
                    "title": f"Orta Düzey Etkileşim: {d1.upper()} + {d2.upper()}",
                    "detail": mech,
                })

        info1, info2 = drug_dict[d1], drug_dict[d2]
        if info1["drug_class"] == info2["drug_class"]:
            duplication += 1
            alerts.append({
                "level": "warning",
                "title": f"Terapötik Duplikasyon ({info1['drug_class']}): {d1} + {d2}",
                "detail": "Aynı farmakolojik sınıftan iki ilaç eşzamanlı kullanılıyor; yan etki riski artar.",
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

    classes = {drug_dict[d]["drug_class"] for d in selected_drugs}
    has_rasi = bool(classes & {"acei", "arb"})
    has_diuretic = bool(classes & {"loop_diuretic", "thiazide_diuretic", "k_sparing_diuretic"})
    has_nsaid = bool(classes & {"nsaid"})
    triple_whammy = int(has_rasi and has_diuretic and has_nsaid)
    if triple_whammy:
        alerts.append({
            "level": "critical",
            "title": "Nefrotoksik Üçlü Darbe (Triple Whammy)",
            "detail": "ACEi/ARB + Diüretik + NSAİİ üçlü kombinasyonu glomerüler filtrasyonu baskılayarak akut böbrek hasarı riskini belirgin artırır.",
        })

    acb_score = sum(int(drug_dict[d]["acb"]) for d in selected_drugs)
    if acb_score >= 3:
        alerts.append({
            "level": "warning",
            "title": f"Yüksek Antikolinerjik Yük (ACB Skoru: {acb_score})",
            "detail": "Toplam ACB >= 3 skoru özellikle ileri yaşta deliryum, düşme ve bilişsel gerileme riskini artırır.",
        })

    qt_drugs = sum(1 for d in selected_drugs if int(drug_dict[d]["qt_risk"]) >= 1)
    serotonergic_cnt = sum(int(drug_dict[d]["serotonergic"]) for d in selected_drugs) + int(req.st_johns_wort_use)
    cns_dep_cnt = sum(int(drug_dict[d]["cns_dep"]) for d in selected_drugs) + int(req.alcohol_use)
    bleeding_cnt = sum(int(drug_dict[d]["bleeding"]) for d in selected_drugs)

    if serotonergic_cnt >= 2:
        alerts.append({
            "level": "critical",
            "title": f"Serotonin Sendromu Riski ({serotonergic_cnt} Serotonerjik Ajan)",
            "detail": "Birden fazla serotonerjik ilaç/bitkisel ürün bir arada; ajitasyon, klonus, hipertermi ve otonomik instabilite açısından izleyin.",
        })
    if cns_dep_cnt >= 2:
        alerts.append({
            "level": "critical",
            "title": f"Kümülatif SSS ve Solunum Depresyonu ({cns_dep_cnt} Ajan)",
            "detail": "Opioid, benzodiazepin, gabapentinoid veya alkol birlikteliği ağır sedasyon ve solunum depresyonu riski taşır.",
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

    if tisdale >= 11:
        alerts.append({
            "level": "critical",
            "title": f"Yüksek QTc Uzaması / Torsades de Pointes Riski (Tisdale: {tisdale})",
            "detail": "QT uzatan ilaç yükü ve klinik risk faktörleri nedeniyle EKG ve elektrolit (K+, Mg2+) takibi zorunludur.",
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

    for d, dose in zip(selected_drugs, doses):
        info = drug_dict[d]
        if age_years < 18 and req.weight_kg < 40:
            ref_max = min(float(info["ped_max_mg_kg"]) * req.weight_kg, float(info["adult_max_mg"]))
        else:
            ref_max = float(info["adult_max_mg"])
        ratio = dose / max(ref_max, 0.001)
        max_dose_ratio = max(max_dose_ratio, ratio)

        if ratio > 1.0:
            alerts.append({
                "level": "critical" if ratio > 1.25 else "warning",
                "title": f"Günlük Maksimum Doz Aşımı: {d.upper()}",
                "detail": f"Girilen doz ({dose} mg), hasta profiline göre önerilen maksimum günlük dozu ({round(ref_max, 2)} mg) %{round((ratio - 1)*100, 1)} aşıyor.",
            })

        d_contras = set(str(info["disease_contra"]).split("|")) - {""}
        matched_dx = d_contras & dx_set
        if matched_dx:
            ddsi_conflict += len(matched_dx)
            tr_dx_names = ", ".join(DX_TR.get(x, x) for x in sorted(matched_dx))
            alerts.append({
                "level": "warning",
                "title": f"İlaç-Hastalık Uyuşmazlığı: {d.upper()}",
                "detail": f"Seçili klinik tanılarla ({tr_dx_names}) kontrendikasyon veya dikkatli kullanım uyarısı mevcut.",
            })

        if info["allergy_group"] and info["allergy_group"] in allergy_set:
            allergy_conflict = 1
            hard_stop = 1
            al_tr = ALLERGY_TR.get(info["allergy_group"], info["allergy_group"])
            alerts.append({
                "level": "critical",
                "title": f"KONTRENDİKE — İlaç Alerjisi: {d.upper()}",
                "detail": f"Hastanın kayıtlı '{al_tr}' alerjisi ile doğrudan/çapraz reaksiyon riski.",
            })

        if age_years < float(info["min_age_years"]):
            pediatric_contra = 1
            if d in {"tramadol", "codeine", "aspirin", "valproic_acid", "ceftriaxone"}:
                hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"Pediatrik Yaş Sınırı Uyarısı: {d.upper()}",
                "detail": f"Bu etken madde {info['min_age_years']} yaş altındaki hastalarda kontrendikedir veya özel güvenlik kısıtlamasına tabidir.",
            })

        if preg_status != "Yok" and int(info["preg_contra"]) == 1:
            pregnancy_contra = 1
            if d in {"warfarin", "lisinopril", "losartan", "valproic_acid", "simvastatin", "atorvastatin"}:
                hard_stop = 1
            alerts.append({
                "level": "critical",
                "title": f"{preg_status} Dönemi Riski: {d.upper()}",
                "detail": f"{preg_status} döneminde fetal/neonatal toksisite riski nedeniyle kaçınılmalıdır.",
            })

        if age_years >= 65 and int(info["beers_risk"]) == 1:
            geriatric_beers += 1

        if int(info["renal_elim"]) == 1 and egfr < 45:
            renal_risk_drugs += 1
            if d == "metformin" and egfr < 30:
                hard_stop = 1
                alerts.append({
                    "level": "critical",
                    "title": "KONTRENDİKE — Ağır Böbrek Yetmezliğinde Metformin",
                    "detail": f"eGFR {egfr} mL/dk/1.73m² (<30) düzeyinde laktik asidoz riski nedeniyle metformin kontrendikedir.",
                })
            else:
                alerts.append({
                    "level": "warning",
                    "title": f"Böbrek Fonksiyonu Doz Ayarı: {d.upper()}",
                    "detail": f"eGFR ({egfr} mL/dk/1.73m²) düşük olduğundan renal atılımlı bu ilaçta birikim riski vardır.",
                })

        if int(info["hepatic_elim"]) == 1 and req.hepatic_status in {"Child_Pugh_B", "Child_Pugh_C"}:
            hepatic_risk_drugs += 1
            alerts.append({
                "level": "warning",
                "title": f"Karaciğer Yetmezliği Uyarısı: {d.upper()}",
                "detail": f"{req.hepatic_status} durumunda hepatik klirens düşüşüne bağlı sistemik maruziyet artışı beklenir.",
            })

        if req.grapefruit_use and "3A4" in str(info["cyp_sub"]):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Greyfurt Suyu Etkileşimi: {d.upper()}",
                "detail": "Bağırsak CYP3A4 inhibisyonu nedeniyle ilaç kan düzeyi tehlikeli biçimde yükselebilir.",
            })
        if req.st_johns_wort_use and ("3A4" in str(info["cyp_sub"]) or "2C9" in str(info["cyp_sub"]) or int(info["serotonergic"])):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Sarı Kantaron Etkileşimi: {d.upper()}",
                "detail": "CYP3A4/2C9 enzim indüksiyonu ile ilaç etkinliğinde ciddi düşüş veya serotonerjik toksisite riski.",
            })
        if req.alcohol_use and (int(info["cns_dep"]) or d in {"paracetamol", "metformin", "warfarin"}):
            food_herbal_conflict += 1
            alerts.append({
                "level": "warning",
                "title": f"Alkol Etkileşimi: {d.upper()}",
                "detail": "Alkol kullanımı ile birlikte hepatotoksisite, kanama, laktik asidoz veya ağır sedasyon riski artar.",
            })

    if ("meropenem" in selected_drugs and "valproic_acid" in selected_drugs) or ("simvastatin" in selected_drugs and "clarithromycin" in selected_drugs):
        hard_stop = 1

    if age_years >= 80 and req.serum_creatinine <= 0.8 and req.weight_kg < 55:
        alerts.append({
            "level": "info",
            "title": "İleri Yaş Sarkopeni / Gizli Böbrek Yetmezliği Notu",
            "detail": "80 yaş üstü ve düşük kas kütlesinde düşük kreatinin değeri gerçek GFR'yi olduğundan yüksek gösterebilir.",
        })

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
        "alcohol_use": int(req.alcohol_use),
        "grapefruit_use": int(req.grapefruit_use),
        "st_johns_wort_use": int(req.st_johns_wort_use),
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
        row_features[f"dx_{dx}"] = int(dx in dx_set)
    for al in ALLERGIES_LIST:
        row_features[f"allergy_{al}"] = int(al in allergy_set)

    df_infer = pd.DataFrame([row_features])[feature_columns]
    ml_pred = str(pipeline.predict(df_infer)[0])
    ml_probs = pipeline.predict_proba(df_infer)[0]
    classes_order = list(pipeline.classes_)
    prob_map = {cls: round(float(p) * 100, 2) for cls, p in zip(classes_order, ml_probs)}

    is_critical_combo = (hard_stop == 1) or (triple_whammy == 1 and egfr < 60)
    final_risk = "High" if is_critical_combo else ml_pred

    return {
        "final_risk_en": final_risk,
        "final_risk_tr": RISK_TR[final_risk],
        "ml_pred_en": ml_pred,
        "ml_pred_tr": RISK_TR[ml_pred],
        "hard_stop": bool(hard_stop),
        "summary": RISK_SUMMARY[final_risk],
        "probabilities": {
            "Düşük (Low)": prob_map.get("Low", 0.0),
            "Orta (Moderate)": prob_map.get("Moderate", 0.0),
            "Yüksek (High)": prob_map.get("High", 0.0),
        },
        "metrics": {
            "age_years": age_years,
            "age_group": age_group,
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