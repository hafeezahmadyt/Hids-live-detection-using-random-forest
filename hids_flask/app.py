from flask import Flask, render_template, jsonify, request
import joblib
import numpy as np
import psutil, ctypes, platform
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# --- Load model bundle ---
bundle = joblib.load(r"C:\Users\Hafeez Ahmad\Desktop\hids_flask\hids_flask\hids_rf_model.joblib")
model = bundle['model']
imputer = bundle['imputer']
features = bundle['features']

# --- Helper: check 64-bit process ---
def is_process_64bit(pid):
    try:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        hProcess = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not hProcess:
            return None
        is_wow64 = ctypes.c_bool(False)
        res = ctypes.windll.kernel32.IsWow64Process(hProcess, ctypes.byref(is_wow64))
        ctypes.windll.kernel32.CloseHandle(hProcess)
        if res == 0:
            return None
        if platform.machine().endswith("64"):
            return not is_wow64.value
        else:
            return False
    except Exception:
        return None

# --- Collect live system features ---
def collect_system_features():
    procs = list(psutil.process_iter(['pid','num_threads','name']))
    nproc = len(procs)
    threads, handles, dlls = [], [], []
    nprocs64bit = 0
    for p in procs:
        try:
            info = p.info
            threads.append(info.get('num_threads', 0) or 0)
            try:
                nh = p.num_handles() if hasattr(p, "num_handles") else 0
            except Exception:
                nh = 0
            handles.append(nh)
            try:
                mm = p.memory_maps()
                dlls.append(len(mm))
            except Exception:
                dlls.append(0)
            pid = info.get('pid')
            if pid is not None and is_process_64bit(pid):
                nprocs64bit += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    feats = {
        'pslist.nproc': int(nproc),
        'pslist.avg_threads': float(np.mean(threads)) if threads else 0.0,
        'pslist.nprocs64bit': int(nprocs64bit),
        'pslist.avg_handlers': float(np.mean(handles)) if handles else 0.0,
        'handles.nhandles': int(np.sum(handles)) if handles else 0,
        'handles.avg_handles_per_proc': float(np.mean(handles)) if handles else 0.0,
        'dlllist.ndlls': int(np.sum(dlls)) if dlls else 0,
        'dlllist.avg_dlls_per_proc': float(np.mean(dlls)) if dlls else 0.0
    }
    return feats

# --- Prediction helper with threshold ---
def predict(features_dict, threshold=0.9):
    X = np.array([features_dict.get(f, 0) for f in features], dtype=float).reshape(1, -1)
    if imputer is not None:
        X = imputer.transform(X)
    proba = model.predict_proba(X)[0].tolist() if hasattr(model, "predict_proba") else [0.0, 0.0]

    # Apply threshold
    pred = 1 if proba[1] >= threshold else 0
    return int(pred), proba

# --- Map feature names to user-friendly labels ---
def format_features(raw_feats):
    mapping = {
        "pslist.nproc": "Number of Processes",
        "pslist.avg_threads": "Average Threads per Process",
        "pslist.nprocs64bit": "64-bit Processes",
        "pslist.avg_handlers": "Average Handles per Process",
        "handles.nhandles": "Total Handles",
        "handles.avg_handles_per_proc": "Average Handles per Process",
        "dlllist.ndlls": "Total DLLs",
        "dlllist.avg_dlls_per_proc": "Average DLLs per Process"
    }
    formatted = {}
    for k, v in raw_feats.items():
        label = mapping.get(k, k)
        formatted[label] = round(v, 2) if isinstance(v, float) else v
    return formatted

# --- Routes ---
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect")
def detect():
    feats = collect_system_features()
    pred, proba = predict(feats)
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    result = {
        "Timestamp": ts,
        "System Status": "Malicious" if pred == 1 else "Benign",
        "Confidence": f"{max(proba):.2f}",
        "Details": format_features(feats)  # ✅ user-friendly labels
    }
    return jsonify(result)

@app.route("/stats")
def stats():
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory().percent
    processes = len(psutil.pids())
    return jsonify({
        "cpu": cpu,
        "memory": memory,
        "processes": processes
    })

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    
    try:
        df = pd.read_csv(file)
        if "Label" in df.columns:
            y_true = df["Label"].tolist()
            df = df.drop(columns=["Label"])
        else:
            y_true = None

        X = df[features]
        X_imp = imputer.transform(X)
        preds = model.predict(X_imp)
        probas = model.predict_proba(X_imp).tolist()

        results = []
        for i, p in enumerate(preds):
            res = {
                "row": i,
                "prediction": "Malicious" if p == 1 else "Benign",
                "confidence": f"{max(probas[i]):.2f}"
            }
            if y_true:
                res["true_label"] = "Malicious" if y_true[i] == 1 else "Benign"
            results.append(res)

        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
