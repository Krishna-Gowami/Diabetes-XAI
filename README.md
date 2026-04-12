# 🏥 Diabetes XAI System v2.0

An end-to-end Clinical Decision Support System (CDSS) for Diabetes Risk Prediction utilizing **CTGAN Synthetic Data Augmentation** and **SHAP Explainable AI**.

## 🌟 Overview
This system is designed to provide high-fidelity diabetes risk assessments while maintaining full transparency. Unlike "black-box" models, this system uses SHAP (SHalpey Additive exPlanations) to tell clinicians *why* a specific prediction was made, highlighting the most influential health markers for each individual patient.

### Key Technical Pillars:
- **CTGAN Augmentation**: Uses Conditional Tabular GANs to handle class imbalance by generating realistic synthetic patient records.
- **Explainable AI (XAI)**: Integrated SHAP analysis for every prediction, providing local (individual) and global feature importance.
- **Production-Ready API**: High-performance FastAPI backend with < 3s end-to-end latency.
- **Modern UI**: React-based dashboard with interactive data visualization of clinical risks.

---

## 📁 Project Architecture
```text
diabetes-xai-system/
├── api/                 # FastAPI REST server & endpoint logic
├── artifacts/           # Versioned models, scalers, and SHAP explainers
├── config/              # YAML configurations & clinical feature schemas
├── data/                # Data lake (raw, processed, synthetic)
├── frontend/            # React + Vite dashboard
├── pipelines/           # Training and Inference orchestrators
├── src/
│   ├── data_processing/ # Data cleaning, SMOTE, & scaling
│   ├── synthetic_data/  # CTGAN training & generation logic
│   ├── models/          # Model training, evaluation, & selection
│   ├── explainability/  # SHAP integration & narrative generation
│   └── inference/       # Real-time preprocessing & prediction
├── tests/               # Pytest suite (Model, API, Inference)
└── requirements.txt     # Python dependencies
```

---

## ⚙️ Setup & Installation

### Prerequisites
- **Python**: 3.8 or higher
- **Node.js**: 18.x or higher
- **Package Manager**: `pip` and `npm`

### 1. Backend Environment
```bash
# Create a virtual environment
python -m venv .venv

# Activate it
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Frontend Environment
```bash
cd frontend
npm install
cd ..
```

### 3. Data Preparation
Ensure the raw dataset is available at:
`data/raw/diabetes.csv`

---

## 🧪 Training & Evaluation

The system supports an automated training pipeline that handles everything from cleaning to model selection.

### Running the Pipeline
```bash
python pipelines/training_pipeline.py
```

### What happens inside?
1. **Cleaning**: Outlier capping (IQR) and missing value imputation.
2. **Balancing**: SMOTE is applied to address initial class imbalance.
3. **Augmentation**: (Optional) CTGAN generates synthetic samples to improve model robustness.
4. **Training**: Trains Logistic Regression, Random Forest, and XGBoost.
5. **Selection**: Automatically selects the best model based on **F1-Score** (Target ≥ 0.78).
6. **Persistence**: Saves the model, scaler, and SHAP explainer to `/artifacts`.

---

## 🚀 Running the System

### 1. Start the Backend API
The API serves predictions and SHAP explanations at `http://localhost:8000`.
```bash
python -m uvicorn api.prediction_api:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Start the Frontend Dashboard
The dashboard allows interactive patient data entry and visualizes results.
```bash
cd frontend
npm run dev
```
Accessible at: `http://localhost:3000`

---

## 🔬 Clinical Feature Schema (BRFSS)

The system is trained on 21 primary features and 5 engineered biomarkers.

| Category | Features |
|----------|----------|
| **Medical History** | HighBP, HighChol, Stroke, HeartDiseaseorAttack |
| **Anthropometric** | BMI, Sex, Age (13 groups) |
| **Lifestyle** | Smoker, PhysActivity, Fruits, Veggies, HvyAlcoholConsump |
| **Self-Report** | GenHlth (1-5), MentHlth (0-30 days), PhysHlth (0-30 days) |
| **Derived (XAI)** | CardioRiskCount, LifestyleRiskCount, BMI_Age Interaction |

---

## 🧪 Testing Suite
We use `pytest` for unit and integration testing.

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src
```

### Test Categories:
- **test_model.py**: Validates model training logic and performance requirements.
- **test_inference.py**: Ensures the preprocessing pipeline handles edge cases correctly.
- **test_synthetic_data.py**: Verifies the distribution of CTGAN-generated data.

---

## 📊 System Topology
```mermaid
graph LR
    A[Patient Data] --> B(FastAPI)
    B --> C{Best Model}
    C --> D[Prediction]
    C --> E[SHAP Explainer]
    D & E --> F[React Dashboard]
    F --> G[Explainable Result]
```

---

## 📜 License
MIT — For academic and clinical research use.
