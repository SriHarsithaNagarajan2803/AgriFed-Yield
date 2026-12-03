"""
SQLite Database Layer for AgriFed-Yield Full-Stack Web Platform.
Manages persistent storage for:
  1. Regional Edge Farm Nodes (geospatial & status registry)
  2. Farm Sensor Telemetry Logs (seeded from crop_yield_dataset.csv + live uploads)
  3. Yield Prediction History & Prescriptive Advisories
  4. Federated Learning Round Audit Logs
"""

import os
import json
import sqlite3
from datetime import datetime
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "agrifed_yield.db")
CSV_PATH = os.path.join(BASE_DIR, "data", "crop_yield_dataset.csv")


def get_connection():
    """Return a configured SQLite connection with Row dict access."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db():
    """Initialize schema tables and seed baseline agricultural records if empty."""
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS farm_nodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            node_code TEXT UNIQUE NOT NULL,
            region_name TEXT NOT NULL,
            district TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            default_crop TEXT NOT NULL,
            avg_ph REAL DEFAULT 6.8,
            avg_temp REAL DEFAULT 29.0,
            avg_humidity REAL DEFAULT 70.0,
            avg_rainfall REAL DEFAULT 1000.0,
            local_records_count INTEGER DEFAULT 0,
            dp_epsilon REAL DEFAULT 2.5,
            status TEXT DEFAULT 'Online',
            last_sync_at TEXT DEFAULT CURRENT_TIMESTAMP,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS telemetry_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            node_code TEXT NOT NULL,
            crop TEXT NOT NULL,
            nitrogen REAL NOT NULL,
            phosphorus REAL NOT NULL,
            potassium REAL NOT NULL,
            soil_ph REAL NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_pct REAL NOT NULL,
            rainfall_mm REAL NOT NULL,
            area_hectares REAL NOT NULL,
            yield_kg_per_ha REAL,
            source TEXT DEFAULT 'edge_sensor',
            recorded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_telemetry_node ON telemetry_logs(node_code);
        CREATE INDEX IF NOT EXISTS idx_telemetry_crop ON telemetry_logs(crop);

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_name TEXT NOT NULL DEFAULT 'Field Staff',
            node_code TEXT NOT NULL,
            crop TEXT NOT NULL,
            nitrogen REAL NOT NULL,
            phosphorus REAL NOT NULL,
            potassium REAL NOT NULL,
            soil_ph REAL NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_pct REAL NOT NULL,
            rainfall_mm REAL NOT NULL,
            area_hectares REAL NOT NULL,
            predicted_yield_kgha REAL NOT NULL,
            total_tons REAL NOT NULL,
            advisory_json TEXT NOT NULL,
            privacy_mode TEXT DEFAULT '(eps=2.5, delta=1e-5)-DP + 8-bit',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS fl_rounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            round_number INTEGER NOT NULL,
            algorithm TEXT NOT NULL,
            train_loss REAL NOT NULL,
            test_rmse REAL NOT NULL,
            test_r2 REAL NOT NULL,
            uplink_kb REAL NOT NULL,
            participating_nodes INTEGER NOT NULL,
            dp_epsilon REAL DEFAULT 2.5,
            quant_bits INTEGER DEFAULT 8,
            executed_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    # 1. Seed 5 regional Tamil Nadu Farm Nodes if empty
    existing_nodes = cur.execute("SELECT COUNT(*) FROM farm_nodes").fetchone()[0]
    if existing_nodes == 0:
        seed_nodes = [
            ("Farm_1_Thanjavur", "Cauvery Delta Zone", "Thanjavur", 10.7870, 79.1378, "Rice", 6.8, 29.5, 78.0, 1250.0, 2.5, "Online"),
            ("Farm_2_Coimbatore", "Western Agro Zone", "Coimbatore", 11.0168, 76.9558, "Maize", 7.2, 27.0, 64.0, 820.0, 2.5, "Online"),
            ("Farm_3_Madurai", "Southern Dry Zone", "Madurai", 9.9252, 78.1198, "Cotton", 7.4, 32.0, 55.0, 680.0, 2.5, "Online"),
            ("Farm_4_Salem", "North-Western Zone", "Salem", 11.6643, 78.1460, "Sugarcane", 6.9, 28.5, 62.0, 910.0, 2.5, "Online"),
            ("Farm_5_Tirunelveli", "Southern Coastal Zone", "Tirunelveli", 8.7139, 77.7567, "Wheat", 7.0, 30.5, 71.0, 1050.0, 2.5, "Online"),
        ]
        cur.executemany(
            """
            INSERT INTO farm_nodes (
                node_code, region_name, district, latitude, longitude,
                default_crop, avg_ph, avg_temp, avg_humidity, avg_rainfall,
                dp_epsilon, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_nodes,
        )

    # 2. Seed telemetry_logs from CSV if empty
    existing_tel = cur.execute("SELECT COUNT(*) FROM telemetry_logs").fetchone()[0]
    if existing_tel == 0 and os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        rows = [
            (
                str(r["Farm_Client"]),
                str(r["Crop"]),
                float(r["Nitrogen"]),
                float(r["Phosphorus"]),
                float(r["Potassium"]),
                float(r["Soil_pH"]),
                float(r["Temperature_C"]),
                float(r["Humidity_pct"]),
                float(r["Rainfall_mm"]),
                float(r["Area_Hectares"]),
                float(r["Yield_kg_per_ha"]),
                "seed_dataset",
            )
            for _, r in df.iterrows()
        ]
        cur.executemany(
            """
            INSERT INTO telemetry_logs (
                node_code, crop, nitrogen, phosphorus, potassium,
                soil_ph, temperature_c, humidity_pct, rainfall_mm,
                area_hectares, yield_kg_per_ha, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    # Sync local_records_count accurately on farm_nodes
    cur.execute(
        """
        UPDATE farm_nodes
        SET local_records_count = (
            SELECT COUNT(*) FROM telemetry_logs
            WHERE telemetry_logs.node_code = farm_nodes.node_code
        )
        """
    )

    # 3. Seed baseline FL rounds if empty
    existing_rounds = cur.execute("SELECT COUNT(*) FROM fl_rounds").fetchone()[0]
    if existing_rounds == 0:
        baseline_rounds = [
            (1, "FedAgri-Opt", 0.2840, 812.4, 0.6580, 0.62, 5, 2.5, 8),
            (2, "FedAgri-Opt", 0.1650, 568.9, 0.8320, 0.62, 5, 2.5, 8),
            (3, "FedAgri-Opt", 0.1020, 419.3, 0.9080, 0.62, 5, 2.5, 8),
            (4, "FedAgri-Opt", 0.0680, 336.1, 0.9410, 0.62, 5, 2.5, 8),
            (5, "FedAgri-Opt", 0.0490, 286.4, 0.9570, 0.62, 5, 2.5, 8),
            (6, "FedAgri-Opt", 0.0390, 259.2, 0.9648, 0.62, 5, 2.5, 8),
            (7, "FedAgri-Opt", 0.0335, 243.8, 0.9690, 0.62, 5, 2.5, 8),
            (8, "FedAgri-Opt", 0.0301, 235.1, 0.9712, 0.62, 5, 2.5, 8),
            (9, "FedAgri-Opt", 0.0284, 231.0, 0.9722, 0.62, 5, 2.5, 8),
            (10, "FedAgri-Opt", 0.0273, 228.93, 0.9728, 0.62, 5, 2.5, 8),
        ]
        cur.executemany(
            """
            INSERT INTO fl_rounds (
                round_number, algorithm, train_loss, test_rmse, test_r2,
                uplink_kb, participating_nodes, dp_epsilon, quant_bits
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            baseline_rounds,
        )

    # 4. Seed 5 initial sample predictions if empty
    existing_preds = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    if existing_preds == 0:
        sample_preds = [
            (
                "Delta Cooperative #1",
                "Farm_1_Thanjavur",
                "Rice",
                95.0, 48.0, 58.0, 6.8, 28.5, 75.0, 1150.0, 2.5,
                3842.5, 9.61,
                json.dumps(["• Soil fertility and agro-climatic indices are within optimal target bounds."]),
            ),
            (
                "Western Agro Station",
                "Farm_2_Coimbatore",
                "Maize",
                92.0, 46.0, 42.0, 7.1, 26.5, 65.0, 840.0, 4.0,
                4185.0, 16.74,
                json.dumps(["• Soil fertility and agro-climatic indices are within optimal target bounds."]),
            ),
            (
                "Madurai Cotton Collective",
                "Farm_3_Madurai",
                "Cotton",
                76.0, 41.0, 45.0, 7.4, 31.5, 56.0, 680.0, 3.2,
                2092.4, 6.70,
                json.dumps(["• Monitor root-zone soil moisture during boll formation stage."]),
            ),
            (
                "Salem Cane Farmers",
                "Farm_4_Salem",
                "Sugarcane",
                122.0, 62.0, 86.0, 6.9, 29.0, 64.0, 950.0, 5.0,
                7120.8, 35.60,
                json.dumps(["• Maintain scheduled drip irrigation to sustain stalk sucrose accumulation."]),
            ),
            (
                "Tirunelveli Wheat Unit",
                "Farm_5_Tirunelveli",
                "Wheat",
                104.0, 56.0, 42.0, 7.0, 24.0, 68.0, 780.0, 2.0,
                3195.2, 6.39,
                json.dumps(["• Soil fertility and agro-climatic indices are within optimal target bounds."]),
            ),
        ]
        cur.executemany(
            """
            INSERT INTO predictions (
                farmer_name, node_code, crop, nitrogen, phosphorus, potassium,
                soil_ph, temperature_c, humidity_pct, rainfall_mm, area_hectares,
                predicted_yield_kgha, total_tons, advisory_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            sample_preds,
        )

    conn.commit()
    conn.close()


def get_dashboard_summary():
    """Return aggregated KPI counts and latest FL metrics from SQLite."""
    conn = get_connection()
    cur = conn.cursor()

    total_nodes = cur.execute("SELECT COUNT(*) FROM farm_nodes").fetchone()[0]
    online_nodes = cur.execute("SELECT COUNT(*) FROM farm_nodes WHERE status = 'Online'").fetchone()[0]
    total_telemetry = cur.execute("SELECT COUNT(*) FROM telemetry_logs").fetchone()[0]
    total_predictions = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    avg_yield = cur.execute("SELECT COALESCE(AVG(predicted_yield_kgha), 0) FROM predictions").fetchone()[0]

    latest_round = cur.execute(
        "SELECT * FROM fl_rounds ORDER BY round_number DESC, id DESC LIMIT 1"
    ).fetchone()

    conn.close()
    return {
        "total_nodes": total_nodes,
        "online_nodes": online_nodes,
        "total_telemetry": total_telemetry,
        "total_predictions": total_predictions,
        "avg_predicted_yield_kgha": round(float(avg_yield), 1),
        "latest_round": dict(latest_round) if latest_round else None,
    }


def list_farm_nodes():
    """Return all registered edge farm nodes with live telemetry counts."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT f.*,
               COALESCE(AVG(t.nitrogen), 85.0) AS avg_n,
               COALESCE(AVG(t.phosphorus), 48.0) AS avg_p,
               COALESCE(AVG(t.potassium), 65.0) AS avg_k,
               COALESCE(AVG(t.yield_kg_per_ha), 3500.0) AS avg_historical_yield
        FROM farm_nodes f
        LEFT JOIN telemetry_logs t ON f.node_code = t.node_code
        GROUP BY f.id
        ORDER BY f.id ASC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_farm_node(data):
    """Register a new regional agricultural edge node in the database."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO farm_nodes (
            node_code, region_name, district, latitude, longitude,
            default_crop, avg_ph, avg_temp, avg_humidity, avg_rainfall,
            dp_epsilon, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["node_code"].strip(),
            data["region_name"].strip(),
            data["district"].strip(),
            float(data["latitude"]),
            float(data["longitude"]),
            data.get("default_crop", "Rice"),
            float(data.get("avg_ph", 6.8)),
            float(data.get("avg_temp", 28.5)),
            float(data.get("avg_humidity", 70.0)),
            float(data.get("avg_rainfall", 1000.0)),
            float(data.get("dp_epsilon", 2.5)),
            "Online",
        ),
    )
    node_id = cur.lastrowid
    conn.commit()
    row = conn.execute("SELECT * FROM farm_nodes WHERE id = ?", (node_id,)).fetchone()
    conn.close()
    return dict(row)


def toggle_farm_status(node_id):
    """Toggle a farm node between Online and Standby."""
    conn = get_connection()
    row = conn.execute("SELECT status FROM farm_nodes WHERE id = ?", (node_id,)).fetchone()
    if not row:
        conn.close()
        return None
    new_status = "Standby" if row["status"] == "Online" else "Online"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "UPDATE farm_nodes SET status = ?, last_sync_at = ? WHERE id = ?",
        (new_status, now_str, node_id),
    )
    conn.commit()
    updated = conn.execute("SELECT * FROM farm_nodes WHERE id = ?", (node_id,)).fetchone()
    conn.close()
    return dict(updated)


def create_prediction(data):
    """Save a computed prediction record to SQLite."""
    conn = get_connection()
    cur = conn.cursor()
    advisory_json = json.dumps(data.get("advisory", []))
    cur.execute(
        """
        INSERT INTO predictions (
            farmer_name, node_code, crop, nitrogen, phosphorus, potassium,
            soil_ph, temperature_c, humidity_pct, rainfall_mm, area_hectares,
            predicted_yield_kgha, total_tons, advisory_json, privacy_mode
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data.get("farmer_name", "Field Staff") or "Field Staff",
            data.get("node_code", "Farm_1_Thanjavur"),
            data["crop"],
            float(data["n"]),
            float(data["p"]),
            float(data["k"]),
            float(data["ph"]),
            float(data["temp"]),
            float(data["hum"]),
            float(data["rain"]),
            float(data["area"]),
            float(data["yield_kgha"]),
            float(data["total_tons"]),
            advisory_json,
            data.get("privacy_mode", "(eps=2.5, delta=1e-5)-DP + 8-bit"),
        ),
    )
    pred_id = cur.lastrowid
    conn.commit()
    row = conn.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    conn.close()
    result = dict(row)
    result["advisory"] = json.loads(result["advisory_json"])
    return result


def list_predictions(search="", crop="", node_code="", limit=100):
    """Query saved prediction logs with optional search and filters."""
    conn = get_connection()
    clauses = []
    params = []
    if search:
        clauses.append("(farmer_name LIKE ? OR node_code LIKE ? OR crop LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like, like])
    if crop:
        clauses.append("crop = ?")
        params.append(crop)
    if node_code:
        clauses.append("node_code = ?")
        params.append(node_code)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM predictions {where_sql} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    rows = conn.execute(sql, params).fetchall()
    conn.close()
    out = []
    for r in rows:
        item = dict(r)
        try:
            item["advisory"] = json.loads(item["advisory_json"])
        except Exception:
            item["advisory"] = []
        out.append(item)
    return out


def delete_prediction(pred_id):
    """Delete a prediction record by ID."""
    conn = get_connection()
    cur = conn.execute("DELETE FROM predictions WHERE id = ?", (int(pred_id),))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def list_telemetry(node_code="", crop="", limit=50, offset=0):
    """List farm sensor telemetry records stored in local edge partitions."""
    conn = get_connection()
    clauses = []
    params = []
    if node_code:
        clauses.append("node_code = ?")
        params.append(node_code)
    if crop:
        clauses.append("crop = ?")
        params.append(crop)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    total = conn.execute(
        f"SELECT COUNT(*) FROM telemetry_logs {where_sql}", params
    ).fetchone()[0]

    rows = conn.execute(
        f"SELECT * FROM telemetry_logs {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
        params + [int(limit), int(offset)],
    ).fetchall()
    conn.close()
    return {"total": total, "items": [dict(r) for r in rows]}


def create_telemetry(data):
    """Store a new in-situ sensor reading in the local edge node DB partition."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO telemetry_logs (
            node_code, crop, nitrogen, phosphorus, potassium,
            soil_ph, temperature_c, humidity_pct, rainfall_mm,
            area_hectares, yield_kg_per_ha, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["node_code"],
            data["crop"],
            float(data["n"]),
            float(data["p"]),
            float(data["k"]),
            float(data["ph"]),
            float(data["temp"]),
            float(data["hum"]),
            float(data["rain"]),
            float(data["area"]),
            float(data["yield_kg_per_ha"]) if data.get("yield_kg_per_ha") not in (None, "") else None,
            data.get("source", "edge_sensor"),
        ),
    )
    tel_id = cur.lastrowid
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        """
        UPDATE farm_nodes
        SET local_records_count = local_records_count + 1,
            last_sync_at = ?
        WHERE node_code = ?
        """,
        (now_str, data["node_code"]),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM telemetry_logs WHERE id = ?", (tel_id,)).fetchone()
    conn.close()
    return dict(row)


def list_fl_rounds():
    """Return Federated Learning round history ordered by round number."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM fl_rounds ORDER BY round_number DESC, id DESC LIMIT 30"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def record_fl_round(round_number, algorithm, train_loss, test_rmse, test_r2, uplink_kb, participating_nodes, dp_epsilon=2.5, quant_bits=8):
    """Persist a newly executed FL round to SQLite and update node sync timestamps."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO fl_rounds (
            round_number, algorithm, train_loss, test_rmse, test_r2,
            uplink_kb, participating_nodes, dp_epsilon, quant_bits
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(round_number),
            algorithm,
            float(train_loss),
            float(test_rmse),
            float(test_r2),
            float(uplink_kb),
            int(participating_nodes),
            float(dp_epsilon),
            int(quant_bits),
        ),
    )
    round_id = cur.lastrowid
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("UPDATE farm_nodes SET last_sync_at = ? WHERE status = 'Online'", (now_str,))
    conn.commit()
    row = conn.execute("SELECT * FROM fl_rounds WHERE id = ?", (round_id,)).fetchone()
    conn.close()
    return dict(row)
