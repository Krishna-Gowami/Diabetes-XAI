import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
import pandas as pd
import shap
from src.utils.load_artifacts import load_all_inference_artifacts

artifacts = load_all_inference_artifacts("artifacts")
explainer = artifacts["shap_explainer"]

# Dummy input
X_input = pd.DataFrame(np.random.rand(1, 16), columns=artifacts["feature_columns"])
shap_values = explainer.shap_values(X_input)

print(f"Type of shap_values: {type(shap_values)}")
if isinstance(shap_values, list):
    print(f"List length: {len(shap_values)}")
    print(f"Shape of first element: {shap_values[0].shape}")
elif isinstance(shap_values, np.ndarray):
    print(f"Array shape: {shap_values.shape}")

print(f"Feature columns length: {len(artifacts['feature_columns'])}")
