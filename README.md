# AgriFed-Yield: Machine Learning & Federated Learning Crop Yield Prediction

**Course:** 23CS1505 - Technical Seminar and Research Writing Laboratory  
**Institution:** Panimalar Engineering College, Department of Computer Science and Engineering  
**Authors:** SRI HARSITHA DN, SOWMYA U  
**Guides:** Mrs. Bhalashri Sethuraman, Dr. Subedha V, Dr. Sangeetha K  

---

## 🌾 Overview
**AgriFed-Yield** is an end-to-end decentralized, privacy-preserving, and communication-efficient machine learning framework designed for collaborative crop yield forecasting across regional farm clients.

### Key Technical Contributions:
1. **Decentralized Edge Intelligence:** 5 regional edge farm clients (*Thanjavur, Coimbatore, Madurai, Salem, Tirunelveli*) train localized models without transmitting raw farm telemetry to the cloud.
2. **FedAgri-Opt Aggregation:** Adaptive variance-weighted coordination mechanism that counters client drift and severe non-IID data distribution across heterogeneous agro-climatic zones.
3. **Differential Privacy Guarantee:** $(\varepsilon = 2.5, \delta = 10^{-5})$-Gaussian noise perturbation active to defend against gradient inversion attacks.
4. **8-bit Parameter Quantization:** Cuts inter-node communication uplink loads by 64.8% to 72.0%.
5. **High Predictive Performance:** Achieves **$R^2 = 0.9728$** and **$\text{RMSE} = 228.93\text{ kg/ha}$**, closely matching centralized benchmark models.

---

## 🚀 How to Run for Faculty / Evaluators

### Option 1: Double-Click Launcher (Fastest)
Double-click `run.bat` in the project folder and choose:
- Press `1` to start the interactive Web Dashboard (Local & same Wi-Fi).
- Press `2` to start the Web Dashboard + a live **Public HTTPS Link** (`localhost.run`) to share with anyone anywhere.
- Press `3` to run the 10-Round Federated Training Pipeline.
- Press `4` to run the CLI prediction tool.

### Option 2: Run via Command Prompt / PowerShell
Open terminal in the project directory:

1. **Launch the Web Dashboard:**
   ```bash
   python app.py
   ```
   Open your browser at: `http://127.0.0.1:5000`

2. **Re-train Federated Learning Pipeline:**
   ```bash
   python train_federated.py
   ```

3. **CLI Crop Prediction:**
   ```bash
   python predict.py
   ```

---

## 📁 Project Directory Structure
```
AgriFed_Yield_ML/
├── app.py                      # Flask Full-Stack Web & REST API Server
├── db.py                       # SQLite Database Schema, Auto-Seeding & CRUD Layer
├── train_federated.py          # Main Federated Training Script (10 Communication Rounds)
├── predict.py                  # Standalone CLI Prediction Engine
├── run.bat                     # Windows One-Click Launcher (Local & Public Share)
├── requirements.txt            # Python Dependencies for Cloud Deployment
├── Procfile                    # Gunicorn Production Entrypoint (Render / Railway)
├── data/
│   ├── crop_yield_dataset.csv  # Multi-Regional Agricultural Dataset (4,000 samples)
│   └── generate_dataset.py     # Agro-climatic data generation script
├── models/
│   ├── edge_model.py           # Edge-resident Proximal Regressor
│   └── federated_coordinator.py# FedAgri-Opt Coordinator with DP & Quantization
├── artifacts/                  # Serialized weights, scalers, and feature transformers
├── outputs/                    # Auto-generated Evaluation Charts & Benchmark Report
│   ├── convergence_curve.png   # RMSE Loss Convergence Plot
│   ├── predicted_vs_actual.png # Scatter Parity Plot
│   ├── model_comparison.png    # Performance vs Uplink Payload Benchmark
│   └── evaluation_report.txt   # Metrics Summary Report
└── templates/
    └── index.html              # Responsive Multi-Section Dashboard & Field Map UI
```

---

## 📊 Benchmark Results

| Model Framework Architecture | Privacy Guarantee | Uplink Load | Test RMSE (kg/ha) | Test $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| **Centralized Random Forest** | None (Raw Data Pooled) | 420.0 MB | 191.42 kg/ha | 0.9810 |
| **Standard FedAvg Baseline** | Partial (Weights Only) | 0.02 MB | 228.28 kg/ha | 0.9730 |
| **AgriFed-Yield (Proposed)** | **100% Edge + $(\varepsilon=2.5)$-DP** | **0.006 MB (72% $\downarrow$)** | **228.93 kg/ha** | **0.9728** |
