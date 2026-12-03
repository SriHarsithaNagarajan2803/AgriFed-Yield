import os
import sys
import io
import csv
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory, Response
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

import db
from predict import predict_crop_yield, load_inference_engine
from models.edge_model import EdgeNeuralRegressor
from models.federated_coordinator import FederatedCoordinator

app = Flask(__name__, template_folder=os.path.join(current_dir, "templates"))

# Ensure SQLite DB and seed data are ready at startup (supports gunicorn / direct run)
db.init_db()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/summary", methods=["GET"])
def api_summary():
    try:
        summary = db.get_dashboard_summary()
        return jsonify({"status": "success", "summary": summary})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        crop = str(data.get("crop", "Rice")).strip()
        if crop not in ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane"]:
            return jsonify({"status": "error", "message": "Unsupported crop selected."}), 400

        farmer_name = str(data.get("farmer_name", "Field Staff")).strip()[:80] or "Field Staff"
        node_code = str(data.get("node_code", "Farm_1_Thanjavur")).strip()[:64] or "Farm_1_Thanjavur"

        n = float(data.get("n", 95.0))
        p = float(data.get("p", 48.0))
        k = float(data.get("k", 58.0))
        ph = float(data.get("ph", 6.8))
        temp = float(data.get("temp", 28.5))
        hum = float(data.get("hum", 75.0))
        rain = float(data.get("rain", 1150.0))
        area = float(data.get("area", 2.5))
        save_to_db = bool(data.get("save", True))

        if area <= 0 or ph < 3.0 or ph > 10.5:
            return jsonify({"status": "error", "message": "Invalid agronomic range (Area must be > 0, pH 3.0-10.5)."}), 400

        yield_kgha, total_tons, advisory = predict_crop_yield(
            crop, n, p, k, ph, temp, hum, rain, area
        )

        saved_record = None
        if save_to_db:
            saved_record = db.create_prediction(
                {
                    "farmer_name": farmer_name,
                    "node_code": node_code,
                    "crop": crop,
                    "n": n,
                    "p": p,
                    "k": k,
                    "ph": ph,
                    "temp": temp,
                    "hum": hum,
                    "rain": rain,
                    "area": area,
                    "yield_kgha": yield_kgha,
                    "total_tons": total_tons,
                    "advisory": advisory,
                }
            )

        return jsonify(
            {
                "status": "success",
                "crop": crop,
                "node_code": node_code,
                "farmer_name": farmer_name,
                "yield_kgha": yield_kgha,
                "total_tons": total_tons,
                "advisory": advisory,
                "saved_record": saved_record,
                "privacy": "Federated Edge Inference (Active)",
            }
        )
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/predictions", methods=["GET"])
def api_list_predictions():
    try:
        search = request.args.get("search", "").strip()
        crop = request.args.get("crop", "").strip()
        node_code = request.args.get("node_code", "").strip()
        limit = min(int(request.args.get("limit", 100)), 500)
        items = db.list_predictions(search=search, crop=crop, node_code=node_code, limit=limit)
        return jsonify({"status": "success", "items": items, "count": len(items)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/predictions/<int:pred_id>", methods=["DELETE"])
def api_delete_prediction(pred_id):
    try:
        deleted = db.delete_prediction(pred_id)
        if not deleted:
            return jsonify({"status": "error", "message": "Prediction record not found."}), 404
        return jsonify({"status": "success", "deleted_id": pred_id})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/predictions/export", methods=["GET"])
def api_export_predictions():
    items = db.list_predictions(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "ID",
            "Created At",
            "Farmer / Staff",
            "Edge Farm Node",
            "Crop",
            "Nitrogen (kg/ha)",
            "Phosphorus (kg/ha)",
            "Potassium (kg/ha)",
            "Soil pH",
            "Temp (C)",
            "Humidity (%)",
            "Rainfall (mm)",
            "Area (Ha)",
            "Predicted Yield (kg/ha)",
            "Total Production (Tons)",
            "Privacy Mode",
        ]
    )
    for r in items:
        writer.writerow(
            [
                r["id"],
                r["created_at"],
                r["farmer_name"],
                r["node_code"],
                r["crop"],
                r["nitrogen"],
                r["phosphorus"],
                r["potassium"],
                r["soil_ph"],
                r["temperature_c"],
                r["humidity_pct"],
                r["rainfall_mm"],
                r["area_hectares"],
                r["predicted_yield_kgha"],
                r["total_tons"],
                r["privacy_mode"],
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=agrifed_predictions_export.csv"},
    )


@app.route("/api/farms", methods=["GET"])
def api_list_farms():
    try:
        farms = db.list_farm_nodes()
        return jsonify({"status": "success", "items": farms})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/farms", methods=["POST"])
def api_create_farm():
    try:
        data = request.get_json(force=True)
        for field in ["node_code", "region_name", "district", "latitude", "longitude"]:
            if not str(data.get(field, "")).strip():
                return jsonify({"status": "error", "message": f"Missing required field: {field}"}), 400
        node = db.create_farm_node(data)
        return jsonify({"status": "success", "item": node}), 201
    except Exception as e:
        msg = "Node code already exists." if "UNIQUE" in str(e).upper() else str(e)
        return jsonify({"status": "error", "message": msg}), 400


@app.route("/api/farms/<int:node_id>/toggle", methods=["PATCH"])
def api_toggle_farm(node_id):
    try:
        node = db.toggle_farm_status(node_id)
        if not node:
            return jsonify({"status": "error", "message": "Farm node not found."}), 404
        return jsonify({"status": "success", "item": node})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/telemetry", methods=["GET"])
def api_list_telemetry():
    try:
        node_code = request.args.get("node_code", "").strip()
        crop = request.args.get("crop", "").strip()
        limit = min(int(request.args.get("limit", 25)), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
        res = db.list_telemetry(node_code=node_code, crop=crop, limit=limit, offset=offset)
        return jsonify({"status": "success", **res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/telemetry", methods=["POST"])
def api_create_telemetry():
    try:
        data = request.get_json(force=True)
        if not data.get("node_code") or not data.get("crop"):
            return jsonify({"status": "error", "message": "node_code and crop are required."}), 400
        item = db.create_telemetry(data)
        return jsonify({"status": "success", "item": item}), 201
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/fl/rounds", methods=["GET"])
def api_list_fl_rounds():
    try:
        rounds = db.list_fl_rounds()
        return jsonify({"status": "success", "items": rounds})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/fl/run-round", methods=["POST"])
def api_run_fl_round():
    """Execute one real collaborative FedAgri-Opt round using SQLite edge partitions."""
    try:
        data = request.get_json(silent=True) or {}
        dp_epsilon = float(data.get("dp_epsilon", 2.5))

        conn = db.get_connection()
        df = pd.read_sql_query(
            """
            SELECT node_code AS Farm_Client, crop AS Crop, nitrogen AS Nitrogen,
                   phosphorus AS Phosphorus, potassium AS Potassium, soil_ph AS Soil_pH,
                   temperature_c AS Temperature_C, humidity_pct AS Humidity_pct,
                   rainfall_mm AS Rainfall_mm, area_hectares AS Area_Hectares,
                   yield_kg_per_ha AS Yield_kg_per_ha
            FROM telemetry_logs
            WHERE yield_kg_per_ha IS NOT NULL
            """,
            conn,
        )
        online_nodes = [
            r["node_code"]
            for r in conn.execute("SELECT node_code FROM farm_nodes WHERE status = 'Online'").fetchall()
        ]
        last_round_row = conn.execute(
            "SELECT COALESCE(MAX(round_number), 0) AS max_r FROM fl_rounds"
        ).fetchone()
        next_round = int(last_round_row["max_r"]) + 1
        conn.close()

        if df.empty or not online_nodes:
            return jsonify({"status": "error", "message": "Need at least one Online node with labeled telemetry."}), 400

        model, poly, scaler_X, scaler_y, raw_feature_cols = load_inference_engine()

        numeric_features = [
            "Nitrogen", "Phosphorus", "Potassium", "Soil_pH",
            "Temperature_C", "Humidity_pct", "Rainfall_mm", "Area_Hectares",
        ]
        crops = ["Cotton", "Maize", "Rice", "Sugarcane", "Wheat"]
        for c in crops:
            df[f"Crop_{c}"] = (df["Crop"].str.lower() == c.lower()).astype(float)

        X_raw = df[raw_feature_cols].values
        y_raw = df["Yield_kg_per_ha"].values

        X_poly = poly.transform(X_raw)
        X_scaled = scaler_X.transform(X_poly)
        y_scaled = scaler_y.transform(y_raw.reshape(-1, 1)).flatten()

        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.20, random_state=42)
        df_train = df.iloc[train_idx]

        clients = []
        for node_code in online_nodes:
            c_mask = (df_train["Farm_Client"] == node_code).values
            c_idx = train_idx[c_mask]
            if len(c_idx) < 5:
                continue
            clients.append(
                {
                    "name": node_code,
                    "model": EdgeNeuralRegressor(alpha=0.005, mu=0.015),
                    "X_train": X_scaled[c_idx],
                    "y_train": y_scaled[c_idx],
                }
            )

        if not clients:
            return jsonify({"status": "error", "message": "No online nodes have sufficient local samples (>=5)."}), 400

        coord = FederatedCoordinator(
            model, dp_epsilon=dp_epsilon, dp_delta=1e-5, dp_enabled=True, quant_enabled=True
        )
        loss_val, round_bytes = coord.run_round(clients, round_num=next_round, algorithm="fedagri_opt")

        pred_scaled = model.predict(X_scaled[test_idx])
        pred_raw = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        rmse = float(root_mean_squared_error(y_raw[test_idx], pred_raw))
        r2 = float(r2_score(y_raw[test_idx], pred_raw))
        uplink_kb = round(round_bytes / 1024.0, 2)

        # Save updated global weights
        weights_path = os.path.join(current_dir, "artifacts", "agrifed_weights.pkl")
        with open(weights_path, "wb") as f:
            pickle.dump(model.get_weights(), f)

        saved_round = db.record_fl_round(
            round_number=next_round,
            algorithm="FedAgri-Opt",
            train_loss=round(loss_val, 4),
            test_rmse=round(rmse, 2),
            test_r2=round(r2, 4),
            uplink_kb=uplink_kb,
            participating_nodes=len(clients),
            dp_epsilon=dp_epsilon,
            quant_bits=8,
        )

        return jsonify({"status": "success", "round": saved_round})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/outputs/<filename>")
def serve_output_file(filename):
    outputs_dir = os.path.join(current_dir, "outputs")
    return send_from_directory(outputs_dir, filename)


@app.route("/api/status", methods=["GET"])
def system_status():
    report_path = os.path.join(current_dir, "outputs", "evaluation_report.txt")
    report_text = ""
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()

    summary = db.get_dashboard_summary()
    return jsonify(
        {
            "status": "online",
            "database": "SQLite Connected (data/agrifed_yield.db)",
            "framework": "AgriFed-Yield Decentralized AI",
            "privacy_guarantee": "(ε=2.5, δ=10^-5) Differential Privacy",
            "quantization": "8-bit Parameter Quantization",
            "summary": summary,
            "report": report_text,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 65)
    print("   Starting AgriFed-Yield Full-Stack Web & SQLite Server...      ")
    print(f"   Local Address : http://127.0.0.1:{port}                      ")
    print("=" * 65)
    app.run(host="0.0.0.0", port=port, debug=False)
