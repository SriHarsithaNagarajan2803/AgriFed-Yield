import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from models.edge_model import EdgeNeuralRegressor

def load_inference_engine():
    artifacts_dir = os.path.join(current_dir, 'artifacts')
    
    with open(os.path.join(artifacts_dir, 'poly.pkl'), 'rb') as f:
        poly = pickle.load(f)
    with open(os.path.join(artifacts_dir, 'scaler_X.pkl'), 'rb') as f:
        scaler_X = pickle.load(f)
    with open(os.path.join(artifacts_dir, 'scaler_y.pkl'), 'rb') as f:
        scaler_y = pickle.load(f)
    with open(os.path.join(artifacts_dir, 'raw_feature_cols.pkl'), 'rb') as f:
        raw_feature_cols = pickle.load(f)
    with open(os.path.join(artifacts_dir, 'agrifed_weights.pkl'), 'rb') as f:
        weights = pickle.load(f)
        
    model = EdgeNeuralRegressor()
    model.set_weights(weights)
    return model, poly, scaler_X, scaler_y, raw_feature_cols

def predict_crop_yield(crop, n, p, k, ph, temp, hum, rain, area):
    model, poly, scaler_X, scaler_y, raw_feature_cols = load_inference_engine()
    
    crops = ['Cotton', 'Maize', 'Rice', 'Sugarcane', 'Wheat']
    row_data = {
        'Nitrogen': float(n),
        'Phosphorus': float(p),
        'Potassium': float(k),
        'Soil_pH': float(ph),
        'Temperature_C': float(temp),
        'Humidity_pct': float(hum),
        'Rainfall_mm': float(rain),
        'Area_Hectares': float(area)
    }
    for c in crops:
        row_data[f'Crop_{c}'] = 1.0 if c.lower() == crop.lower() else 0.0
        
    df_in = pd.DataFrame([row_data])
    df_in = df_in[raw_feature_cols] # Ensure strict column order
    
    X_poly = poly.transform(df_in.values)
    X_scaled = scaler_X.transform(X_poly)
    
    pred_scaled = model.predict(X_scaled)
    pred_yield_kgha = float(scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0])
    pred_yield_kgha = max(400.0, round(pred_yield_kgha, 1))
    total_yield_tons = round((pred_yield_kgha * float(area)) / 1000.0, 2)
    
    # Agronomic recommendations
    advisory = []
    if float(n) < 65.0:
        advisory.append("• Soil Nitrogen is deficient. Apply urea top-dressing.")
    elif float(n) > 125.0:
        advisory.append("• High Nitrogen detected. Curtail fertilizer to prevent vegetative lodging.")
        
    if float(ph) < 6.0:
        advisory.append("• Acidic soil detected. Apply agricultural lime (calcium carbonate).")
    elif float(ph) > 7.8:
        advisory.append("• Alkaline soil detected. Apply gypsum or compost.")
        
    if float(rain) < 650.0 and crop.lower() in ['rice', 'sugarcane']:
        advisory.append("• Precipitation deficit alert! Supplement with drip or canal irrigation.")
        
    if not advisory:
        advisory.append("• Soil fertility and agro-climatic indices are within optimal target bounds.")
        
    return pred_yield_kgha, total_yield_tons, advisory

def interactive_cli():
    print("=" * 68)
    print("      AGRIFED-YIELD: CROP YIELD PREDICTION & INFERENCE ENGINE       ")
    print("=" * 68)
    print("  Privacy Guarantee: Federated Edge Model (Decentralized Inference)\n")
    
    crop = input("Enter Crop [Rice / Wheat / Maize / Cotton / Sugarcane]: ").strip().capitalize()
    if crop not in ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane']:
        crop = 'Rice'
        print("  -> Defaulted to Rice.")
        
    try:
        n = float(input("Enter Soil Nitrogen (N) [20 - 140 kg/ha]        : ") or 95)
        p = float(input("Enter Soil Phosphorus (P) [10 - 90 kg/ha]       : ") or 48)
        k = float(input("Enter Soil Potassium (K) [15 - 120 kg/ha]        : ") or 58)
        ph = float(input("Enter Soil pH [5.0 - 8.5]                        : ") or 6.8)
        temp = float(input("Enter Average Temperature (°C) [18 - 40°C]       : ") or 28.5)
        hum = float(input("Enter Relative Humidity (%) [40 - 95%]           : ") or 75.0)
        rain = float(input("Enter Seasonal Rainfall (mm) [400 - 2000 mm]     : ") or 1150.0)
        area = float(input("Enter Farm Area in Hectares                      : ") or 2.5)
    except ValueError:
        print("Invalid input; using default telemetry values.")
        n, p, k, ph, temp, hum, rain, area = 95, 48, 58, 6.8, 28.5, 75.0, 1150.0, 2.5
        
    yield_kgha, total_tons, advisory = predict_crop_yield(crop, n, p, k, ph, temp, hum, rain, area)
    
    print("\n" + "=" * 68)
    print("                      PREDICTION RESULTS                        ")
    print("=" * 68)
    print(f"  • Selected Crop               : {crop}")
    print(f"  • Farm Field Size             : {area} Hectares")
    print(f"  • Predicted Crop Yield Rate   : {yield_kgha:,.1f} kg / hectare")
    print(f"  • Estimated Total Production  : {total_tons:,.2f} Metric Tons")
    print("  • Agronomic Prescriptive Advisory:")
    for adv in advisory:
        print(f"    {adv}")
    print("  • Privacy Security Status     : [OK] ZERO raw farm data exposed to cloud")
    print("=" * 68)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="AgriFed-Yield Inference Engine")
    parser.add_argument('--crop', type=str, default=None)
    parser.add_argument('--n', type=float, default=95.0)
    parser.add_argument('--p', type=float, default=48.0)
    parser.add_argument('--k', type=float, default=58.0)
    parser.add_argument('--ph', type=float, default=6.8)
    parser.add_argument('--temp', type=float, default=28.5)
    parser.add_argument('--hum', type=float, default=75.0)
    parser.add_argument('--rain', type=float, default=1150.0)
    parser.add_argument('--area', type=float, default=2.5)
    args = parser.parse_args()
    
    if args.crop:
        yield_kgha, total_tons, advisory = predict_crop_yield(
            args.crop, args.n, args.p, args.k, args.ph, args.temp, args.hum, args.rain, args.area
        )
        print(f"Predicted Yield: {yield_kgha:.1f} kg/ha ({total_tons:.2f} Metric Tons)")
    else:
        interactive_cli()
