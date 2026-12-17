"""
PackScope (demo/app.py) - Công cụ phân tích tĩnh tệp PE bằng Entropy và Học máy 2 giai đoạn.

Chỉ đọc byte tĩnh của tệp, tuyệt đối không thực thi tệp.
Khởi chạy từ thư mục gốc repository:
    python demo/app.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

try:
    import pefile
except ImportError:
    pefile = None

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DEMO_DIR = ROOT / "demo"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from entropy_features import (  # noqa: E402
    EXTRA_FEATURE_NAMES,
    FEATURE_NAMES,
    extract_features,
    shannon_entropy,
    window_entropies,
)

STAGE1_DIR = ROOT / "results_packed"
STAGE2_DIR = ROOT / "results_mal_extra"

SAMPLE_LABELS = {
    "family04_clean.exe": "family04_clean.exe (Nguyên bản)",
    "family04_upx.exe": "family04_upx.exe (Nén UPX)",
    "family04_strings.exe": "family04_strings.exe (Che chuỗi XOR)",
    "family04_flat.exe": "family04_flat.exe (Làm phẳng CFG)",
}

app = Flask(__name__, template_folder=str(DEMO_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # Giới hạn 50 MB / tệp


def _load_stage(model_dir: Path):
    model_path = model_dir / "random_forest.joblib"
    feats_path = model_dir / "feature_names.json"
    if not model_path.exists() or not feats_path.exists():
        raise FileNotFoundError(f"Thiếu mô hình hoặc feature_names.json trong {model_dir}.")
    model = joblib.load(model_path)
    with open(feats_path, "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    return model, feature_names


S1_MODEL, S1_FEATS = _load_stage(STAGE1_DIR)
S2_MODEL, S2_FEATS = _load_stage(STAGE2_DIR)


def _predict_stage(model, feature_names: list[str], feats: dict) -> tuple[int, float]:
    row = pd.DataFrame([[feats[col] for col in feature_names]], columns=feature_names)
    pred = int(model.predict(row)[0])
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        prob = float(model.predict_proba(row)[0][pos_idx])
    else:
        prob = float(pred)
    return pred, prob


def _inspect_sections(data: bytes) -> list[dict]:
    """Đọc bảng section PE phục vụ hiển thị trực quan (không dùng tên section làm đầu vào ML)."""
    if pefile is None or not data:
        return []
    try:
        pe = pefile.PE(data=data, fast_load=True)
    except Exception:
        return []

    rows = []
    try:
        for sec in getattr(pe, "sections", []):
            raw_name = sec.Name.rstrip(b"\x00").decode("utf-8", errors="replace") or "(unnamed)"
            raw_bytes = sec.get_data()
            ent = shannon_entropy(raw_bytes) if raw_bytes else 0.0
            ch = sec.Characteristics
            perms = "".join([
                "R" if (ch & 0x40000000) else "-",
                "W" if (ch & 0x80000000) else "-",
                "X" if (ch & 0x20000000) else "-",
            ])
            rows.append({
                "name": raw_name,
                "raw_size": int(sec.SizeOfRawData),
                "virtual_size": int(sec.Misc_VirtualSize),
                "entropy": round(ent, 4),
                "perms": perms,
            })
    except Exception:
        pass
    finally:
        try:
            pe.close()
        except Exception:
            pass
    return rows


def _downsample(values: list[float], max_points: int = 160) -> list[dict]:
    n = len(values)
    if n == 0:
        return []
    if n <= max_points:
        return [{"kb": i + 1, "entropy": round(v, 4)} for i, v in enumerate(values)]
    step = n / max_points
    out = []
    for k in range(max_points):
        idx = min(int(k * step), n - 1)
        out.append({"kb": idx + 1, "entropy": round(values[idx], 4)})
    return out


def analyze_payload(filename: str, data: bytes) -> dict:
    sha256 = hashlib.sha256(data).hexdigest()
    feats = extract_features(data)
    win_ents = window_entropies(data) if data else []
    is_empty = len(data) == 0
    is_pe = bool(feats.get("is_pe", 0))
    sections = _inspect_sections(data) if is_pe and not is_empty else []

    stage1 = None
    stage2 = None
    if is_pe and not is_empty:
        p1, prob1 = _predict_stage(S1_MODEL, S1_FEATS, feats)
        p2, prob2 = _predict_stage(S2_MODEL, S2_FEATS, feats)
        stage1 = {
            "pred": p1,
            "prob": round(prob1, 4),
            "label": "Đã đóng gói (Packed)" if p1 == 1 else "Nguyên bản (Unpacked)",
            "threshold_gt7": bool(feats["file_entropy"] > 7.0),
        }
        stage2 = {
            "pred": p2,
            "prob": round(prob2, 4),
            "label": "Nghi ngờ mã độc (Malicious)" if p2 == 1 else "Lành tính (Benign)",
        }

    return {
        "filename": filename,
        "sha256": sha256,
        "is_empty": is_empty,
        "is_pe": is_pe,
        "core_features": {k: feats[k] for k in FEATURE_NAMES},
        "extra_features": {k: feats[k] for k in EXTRA_FEATURE_NAMES},
        "sections": sections,
        "window_profile": _downsample(win_ents),
        "window_count": len(win_ents),
        "stage1": stage1,
        "stage2": stage2,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def list_samples():
    items = []
    for fname, label in SAMPLE_LABELS.items():
        fpath = DEMO_DIR / fname
        if fpath.exists():
            items.append({
                "filename": fname,
                "label": label,
                "size": fpath.stat().st_size,
            })
    return jsonify({"samples": items})


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "app_name": "PackScope",
        "stage1": {
            "title": "Phát hiện đóng gói (Packing)",
            "algorithm": "Random Forest",
            "source": "results_packed",
            "n_features": len(S1_FEATS),
            "features": S1_FEATS,
        },
        "stage2": {
            "title": "Đánh giá tín hiệu mã độc (Malware)",
            "algorithm": "Random Forest",
            "source": "results_mal_extra",
            "n_features": len(S2_FEATS),
            "features": S2_FEATS,
            "reason": "Đạt F1 = 72,21% và giảm FPR xuống 21,51% trên nhóm tệp đã đóng gói (cao hơn bản 6 đặc trưng).",
        },
        "dataset": {
            "source": "Packware (3.000 mẫu Windows PE)",
            "groups": "A = 1.000 (Benign Unpacked), B = 1.000 (Benign Packed), C = 0, D = 1.000 (Malware Packed)",
            "split": "GroupShuffleSplit 80/20 theo 2.913 group_id chống rò rỉ dữ liệu.",
            "note": "Công cụ chỉ đọc byte tĩnh, không thực thi tệp. Tên section chỉ dùng để quan sát trực quan và không đưa vào mô hình học máy.",
        },
    })


@app.route("/api/analyze", methods=["POST"])
def analyze_endpoint():
    sample_name = request.form.get("sample", "").strip()
    if sample_name:
        if sample_name not in SAMPLE_LABELS:
            return jsonify({"error": "Tệp mẫu không hợp lệ."}), 400
        fpath = DEMO_DIR / sample_name
        if not fpath.exists():
            return jsonify({"error": f"Không tìm thấy tệp mẫu {sample_name}."}), 404
        return jsonify(analyze_payload(sample_name, fpath.read_bytes()))

    if "file" not in request.files:
        return jsonify({"error": "Chưa chọn tệp để phân tích."}), 400
    fobj = request.files["file"]
    fname = fobj.filename or "uploaded_file"
    data = fobj.read()
    return jsonify(analyze_payload(fname, data))


if __name__ == "__main__":
    print("PackScope đang chạy trên cổng 5050 (localhost:5050)")
    app.run(host="127.0.0.1", port=5050, debug=False)
