from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="İlaç Etkileşimi Risk Sınıflandırma API")

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

df_ref = pd.read_csv("datasets/drug_reference.csv")
df_ref["drug"] = df_ref["drug"].str.strip().str.lower().str.replace(" ", "_", regex=False)
ref_map = df_ref.set_index("drug")["ref_max_daily_mg"].to_dict()

# Arayüzdeki açılır liste için ilaç ve sınıf eşleşmelerini hazırla
df_clean = pd.read_csv("datasets/drug_interaction_clean.csv")
drug_pairs = pd.concat([
    df_clean[["drug_a", "drug_a_class"]].rename(columns={"drug_a": "drug", "drug_a_class": "drug_class"}),
    df_clean[["drug_b", "drug_b_class"]].rename(columns={"drug_b": "drug", "drug_b_class": "drug_class"})
]).drop_duplicates("drug").sort_values("drug")
DRUG_LIST = drug_pairs.to_dict(orient="records")

RISK_EN = {0: "Low", 1: "Medium", 2: "High"}
RISK_TR = {0: "Düşük", 1: "Orta", 2: "Yüksek"}
RISK_ACIKLAMA = {
    0: "Düşük etkileşim riski. Standart takip yeterlidir.",
    1: "Orta düzey etkileşim riski. Doz ayarı veya yakın klinik takip önerilir.",
    2: "Yüksek etkileşim riski! Ciddi yan etki olasılığı nedeniyle hekim/eczacı değerlendirmesi gereklidir."
}

class PredictionInput(BaseModel):
    age: float = 65.0
    sex: str = "M"
    weight_kg: float = 75.0
    renal_function: str = "Normal"
    num_comorbidities: float = 2.0
    num_concurrent_drugs: float = 4.0
    drug_a: str = "warfarin"
    drug_a_class: str = "anticoagulant"
    dose_a_mg: float = 5.0
    drug_b: str = "aspirin"
    drug_b_class: str = "antiplatelet_nsaid"
    dose_b_mg: float = 100.0
    treatment_duration_days: float = 30.0

@app.get("/")
def home():
    return FileResponse("api/index.html")

@app.get("/drugs")
def get_drugs():
    return DRUG_LIST

@app.post("/predict")
def predict_risk(data: PredictionInput):
    drug_a = data.drug_a.strip().lower().replace(" ", "_")
    drug_b = data.drug_b.strip().lower().replace(" ", "_")

    if drug_a not in ref_map or drug_b not in ref_map:
        raise HTTPException(status_code=400, detail="Girilen ilaç adı referans listesinde bulunamadı.")

    row = {
        "age": data.age,
        "sex": data.sex,
        "weight_kg": data.weight_kg,
        "renal_function": data.renal_function,
        "num_comorbidities": data.num_comorbidities,
        "num_concurrent_drugs": data.num_concurrent_drugs,
        "drug_a": drug_a,
        "drug_a_class": data.drug_a_class.strip().lower(),
        "dose_a_mg": data.dose_a_mg,
        "drug_b": drug_b,
        "drug_b_class": data.drug_b_class.strip().lower(),
        "dose_b_mg": data.dose_b_mg,
        "treatment_duration_days": data.treatment_duration_days,
        "dose_a_ratio": data.dose_a_mg / ref_map[drug_a],
        "dose_b_ratio": data.dose_b_mg / ref_map[drug_b],
    }

    input_df = pd.DataFrame([row])
    input_encoded = pd.get_dummies(input_df)
    input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)
    input_scaled = scaler.transform(input_aligned)

    pred_class = int(model.predict(input_scaled)[0])
    probs = model.predict_proba(input_scaled)[0]

    return {
        "predicted_risk": RISK_EN[pred_class],
        "tahmin_edilen_risk": RISK_TR[pred_class],
        "aciklama": RISK_ACIKLAMA[pred_class],
        "olasiliklar": {
            "Düşük (Low)": f"%{round(float(probs[0]) * 100, 2)}",
            "Orta (Medium)": f"%{round(float(probs[1]) * 100, 2)}",
            "Yüksek (High)": f"%{round(float(probs[2]) * 100, 2)}",
        }
    }