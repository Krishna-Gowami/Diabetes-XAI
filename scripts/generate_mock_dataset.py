import json
import numpy as np
import pandas as pd
from pathlib import Path

def generate_mock_data(num_samples=10000, seed=42):
    np.random.seed(seed)
    
    with open('config/feature_schema.json', 'r') as f:
        schema = json.load(f)

    data = {}
    
    for feature in schema['features']:
        name = feature['name']
        ftype = feature['type']
        
        if ftype == 'continuous':
            low, high = feature['min'], feature['max']
            data[name] = np.random.uniform(low, high, num_samples)
        elif ftype == 'binary':
            data[name] = np.random.choice([0, 1], num_samples)
        elif ftype == 'categorical' and 'values' in feature:
            data[name] = np.random.choice(feature['values'], num_samples)
        elif ftype == 'ordinal' and 'values' in feature:
            data[name] = np.random.choice(feature['values'], num_samples)
            
    # Add deprecated feature to test removal
    data['SkinThickness'] = np.random.uniform(0, 99, num_samples)
    
    # Generate Target
    # Let's introduce some correlation: Higher GlucoseLevel -> higher chance of diabetes
    glucose = data['GlucoseLevel']
    target_probs = np.zeros((num_samples, 3))
    
    for i in range(num_samples):
        if glucose[i] < 140:
            probs = [0.8, 0.15, 0.05]
        elif glucose[i] < 200:
            probs = [0.2, 0.6, 0.2]
        else:
            probs = [0.05, 0.15, 0.8]
        target_probs[i] = probs
        
    targets = [np.random.choice([0, 1, 2], p=target_probs[i]) for i in range(num_samples)]
    data['Diabetes_012'] = targets
    
    df = pd.DataFrame(data)
    
    out_dir = Path('data/raw')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'diabetes.csv'
    df.to_csv(out_path, index=False)
    print(f"Generated mock dataset with {num_samples} samples at {out_path}")

if __name__ == "__main__":
    generate_mock_data()
