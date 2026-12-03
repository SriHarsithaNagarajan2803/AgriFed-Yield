import os
import numpy as np
import pandas as pd

def generate_crop_data(num_samples=3500, random_seed=42):
    np.random.seed(random_seed)
    
    crops = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane']
    regions = [
        ('Farm_1_Thanjavur', 0.28),    # Cauvery Delta Zone
        ('Farm_2_Coimbatore', 0.22),   # Western Agro Zone
        ('Farm_3_Madurai', 0.18),      # Southern Dry Zone
        ('Farm_4_Salem', 0.17),        # North-Western Zone
        ('Farm_5_Tirunelveli', 0.15)   # Southern Coastal Zone
    ]
    
    region_names = [r[0] for r in regions]
    region_probs = [r[1] for r in regions]
    
    assigned_regions = np.random.choice(region_names, size=num_samples, p=region_probs)
    
    # Regional baseline climate characteristics
    region_climate_offsets = {
        'Farm_1_Thanjavur':   {'temp': 29.5, 'temp_std': 2.8, 'humidity': 78.0, 'rain': 1250.0, 'rain_std': 220.0, 'ph_mean': 6.8},
        'Farm_2_Coimbatore':  {'temp': 27.0, 'temp_std': 2.5, 'humidity': 64.0, 'rain': 820.0,  'rain_std': 180.0, 'ph_mean': 7.2},
        'Farm_3_Madurai':     {'temp': 32.0, 'temp_std': 3.1, 'humidity': 55.0, 'rain': 680.0,  'rain_std': 160.0, 'ph_mean': 7.4},
        'Farm_4_Salem':       {'temp': 28.5, 'temp_std': 2.9, 'humidity': 62.0, 'rain': 910.0,  'rain_std': 190.0, 'ph_mean': 6.9},
        'Farm_5_Tirunelveli': {'temp': 30.5, 'temp_std': 2.6, 'humidity': 71.0, 'rain': 1050.0, 'rain_std': 210.0, 'ph_mean': 7.0}
    }
    
    data = []
    for reg in assigned_regions:
        clim = region_climate_offsets[reg]
        crop = np.random.choice(crops)
        
        # Soil features
        n = np.clip(np.random.normal(85.0, 28.0), 20.0, 150.0)
        p = np.clip(np.random.normal(48.0, 18.0), 10.0, 100.0)
        k = np.clip(np.random.normal(65.0, 24.0), 15.0, 140.0)
        ph = np.clip(np.random.normal(clim['ph_mean'], 0.45), 5.2, 8.4)
        
        # Weather features
        temp = np.clip(np.random.normal(clim['temp'], clim['temp_std']), 18.0, 42.0)
        hum = np.clip(np.random.normal(clim['humidity'], 8.5), 35.0, 95.0)
        rain = np.clip(np.random.normal(clim['rain'], clim['rain_std']), 300.0, 2100.0)
        
        area = round(float(np.random.uniform(1.0, 15.0)), 1)
        
        # Crop-specific response models (in kg per hectare)
        if crop == 'Rice':
            base_yield = 3800.0
            n_opt, p_opt, k_opt = 100.0, 50.0, 50.0
            temp_opt, rain_opt = 27.0, 1300.0
        elif crop == 'Wheat':
            base_yield = 3200.0
            n_opt, p_opt, k_opt = 110.0, 60.0, 40.0
            temp_opt, rain_opt = 23.0, 750.0
        elif crop == 'Maize':
            base_yield = 4200.0
            n_opt, p_opt, k_opt = 90.0, 45.0, 40.0
            temp_opt, rain_opt = 26.0, 850.0
        elif crop == 'Cotton':
            base_yield = 2100.0
            n_opt, p_opt, k_opt = 75.0, 40.0, 45.0
            temp_opt, rain_opt = 29.0, 700.0
        else: # Sugarcane
            base_yield = 72000.0 / 10.0 # Standardized to ~7200 kg/ha equivalent sugar yield
            n_opt, p_opt, k_opt = 130.0, 65.0, 90.0
            temp_opt, rain_opt = 30.0, 1500.0
            
        # Agronomic response calculation
        # Quadratic penalty for deviation from optimal nutrient & weather values
        n_factor = 1.0 - 0.00008 * ((n - n_opt) ** 2)
        p_factor = 1.0 - 0.00015 * ((p - p_opt) ** 2)
        k_factor = 1.0 - 0.00012 * ((k - k_opt) ** 2)
        temp_factor = 1.0 - 0.0035 * ((temp - temp_opt) ** 2)
        rain_factor = 1.0 - 0.0000012 * ((rain - rain_opt) ** 2)
        ph_factor = 1.0 - 0.08 * ((ph - 6.8) ** 2)
        
        factors = np.clip([n_factor, p_factor, k_factor, temp_factor, rain_factor, ph_factor], 0.65, 1.15)
        combined_factor = np.mean(factors) * 0.7 + np.min(factors) * 0.3 # Liebig's law blending
        
        noise = np.random.normal(0, base_yield * 0.04) # 4% environmental stochasticity
        yield_val = (base_yield * combined_factor) + noise
        yield_val = max(500.0, round(float(yield_val), 1))
        
        data.append({
            'Farm_Client': reg,
            'Crop': crop,
            'Nitrogen': round(float(n), 1),
            'Phosphorus': round(float(p), 1),
            'Potassium': round(float(k), 1),
            'Soil_pH': round(float(ph), 2),
            'Temperature_C': round(float(temp), 1),
            'Humidity_pct': round(float(hum), 1),
            'Rainfall_mm': round(float(rain), 1),
            'Area_Hectares': area,
            'Yield_kg_per_ha': yield_val
        })
        
    df = pd.DataFrame(data)
    return df

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, 'crop_yield_dataset.csv')
    df = generate_crop_data(num_samples=4000)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} samples across 5 farm clients.")
    print(f"Saved to: {output_path}")
    print(df.head())
