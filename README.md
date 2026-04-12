# Diabetes XAI System

## 🏥 Overview
End-to-end Diabetes Risk Prediction system with **CTGAN Synthetic Data Augmentation** and **SHAP Explainable AI**.

| Feature | Detail |
|---------|--------|
| **Models** | Logistic Regression, Random Forest, XGBoost |
| **Augmentation** | CTGAN (Conditional Tabular GAN) |
| **Explainability** | SHAP TreeExplainer / LinearExplainer |
| **Target F1** | ≥ 0.78 on diabetic class |
| **Inference SLA** | < 3 seconds end-to-end |

---

## 📁 Project Structure
```
diabetes-xai-system/
├── config/              # YAML config + feature schema JSON
├── data/raw|processed|synthetic/
├── artifacts/           # Saved model, scaler, CTGAN, SHAP
├── src/
│   ├── data_processing/ # load, clean, split, SMOTE
│   ├── synthetic_data/  # CTGAN train + generate
│   ├── models/          # train + evaluate + select
│   ├── explainability/  # SHAP + text explanation
│   ├── inference/       # preprocess + predict + explain
│   └── utils/           # logger, save/load artifacts
├── pipelines/           # Training & Inference orchestrators
├── api/                 # FastAPI REST server
├── frontend/            # React + Node.js dashboard
├── tests/               # pytest suites
└── logs/                # Rotating log files
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare data
Place your diabetes CSV at `data/raw/diabetes.csv`.

### 3. Run training pipeline
```bash
python pipelines/training_pipeline.py
```

### 4. Start the API
```bash
python -m uvicorn api.prediction_api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Start the frontend
```bash
cd frontend
npm install
npm run dev
```

---

## 🔬 Clinical Features (16)

| Feature | Type | SHAP Weight |
|---------|------|-------------|
| GlucoseLevel | Continuous | 0.42 |
| HbA1c | Continuous | 0.38 |
| FastingGlucose | Continuous | 0.30 |
| BMI | Continuous | 0.21 |
| Age | Continuous | 0.18 |
| DiabetesPedigreeFunction | Continuous | 0.14 |
| GenHealth | Ordinal | 0.11 |
| LipidLevel | Continuous | 0.15 |
| FamilyHistoryDiabetes | Binary | 0.12 |
| Hypertension | Binary | 0.10 |
| HighCholesterol | Binary | 0.09 |
| DiffWalk | Binary | 0.09 |
| HeartDiseaseHistory | Binary | 0.08 |
| SmokingStatus | Categorical | 0.06 |
| FruitsVeggies | Binary | 0.05 |
| Income | Ordinal | 0.04 |

---

## 🧪 Testing
```bash
pytest tests/ -v --cov=src
```

---

## 📋 API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "GlucoseLevel": 180,
    "HbA1c": 7.2,
    "FastingGlucose": 126,
    "LipidLevel": 210,
    "BMI": 32.1,
    "Age": 55,
    "DiabetesPedigreeFunction": 0.627,
    "FamilyHistoryDiabetes": 1,
    "Hypertension": 1,
    "HighCholesterol": 1,
    "HeartDiseaseHistory": 0,
    "SmokingStatus": "former",
    "FruitsVeggies": 0,
    "GenHealth": 3,
    "DiffWalk": 0,
    "Income": 4
  }'
```

---

## 📜 License
MIT — for academic and research use.
