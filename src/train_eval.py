"""
train_eval.py - Huấn luyện và đánh giá. Hai giai đoạn, cùng một quy trình:

 Giai đoạn 1 (--target packed)    : positive = packed. So sánh: ngưỡng tay 7.0, cây nhỏ, Random Forest.
 Giai đoạn 2 (--target malicious) : positive = malware. So sánh: đoán đa số (đối chứng), cây nhỏ, Random Forest.

Bảng đầu vào (CSV) cần: các cột trong FEATURE_NAMES (và các cột thêm nếu dùng --extra-features),
cộng packed (0/1), malicious (0/1), group_id.

Giai đoạn 2 báo cáo RIÊNG trong nhóm packed và nhóm unpacked (strata_packed / strata_unpacked),
để thấy mô hình có học tín hiệu mã độc thật hay chỉ học "đã pack thì là mã độc".

Quy trình:
 1. Chia train/test THEO NHÓM (group_id): cùng một chương trình gốc không nằm ở cả hai phía.
 2. GroupKFold trong phần train để so sánh mô hình (validation).
 3. Huấn luyện trên toàn bộ dev, rồi chạy test ĐÚNG MỘT LẦN.
 4. Báo cáo confusion matrix, Accuracy, Precision, Recall, F1, FPR, FNR theo từng nhóm strata.

Ví dụ lệnh:
 python src/train_eval.py data/processed/features.csv --target packed --out results_packed
 python src/train_eval.py data/processed/features.csv --target malicious --out results_malicious
 python src/train_eval.py data/processed/features.csv --target malicious --extra-features col_a,col_b --out results_mal_extra
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from entropy_features import FEATURE_NAMES

SEED = 42


class ThresholdBaseline:
    """Đối chứng: packed nếu entropy cột `column` > ngưỡng viết tay."""

    def __init__(self, column="file_entropy", threshold=7.0):
        self.column = column
        self.threshold = threshold

    def fit(self, X, y):
        return self

    def predict(self, X):
        return (X[self.column] > self.threshold).astype(int).to_numpy()


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else None
    prec = div(tp, tp + fp)
    rec = div(tp, tp + fn)
    if prec is not None and rec is not None and (prec + rec) > 0:
        f1 = float(2 * prec * rec / (prec + rec))
    elif len(y_true) > 0:
        f1 = 0.0
    else:
        f1 = None
    return {
        "n": int(len(y_true)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "accuracy": div(tp + tn, len(y_true)),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "FPR": div(fp, fp + tn),
        "FNR": div(fn, fn + tp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Đường dẫn tới bảng đặc trưng features.csv")
    ap.add_argument("--out", default="results", help="Thư mục lưu kết quả")
    ap.add_argument("--test-size", type=float, default=0.2, help="Tỷ lệ tập test (mặc định 0.2)")
    ap.add_argument("--target", choices=["packed", "malicious"], default="packed")
    ap.add_argument(
        "--extra-features",
        default="",
        help="Tên cột thêm (cách nhau bằng dấu phẩy), ví dụ cột có sẵn trong Packware",
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    if "malicious" not in df.columns:
        df["malicious"] = 0

    other = "malicious" if a.target == "packed" else "packed"  # cột dùng để chia nhóm báo cáo
    extra = [c.strip() for c in a.extra_features.split(",") if c.strip()]
    feats = list(dict.fromkeys(FEATURE_NAMES + extra))

    if a.target == "malicious" and "packed" in feats:
        raise SystemExit("Lỗi: Không đưa nhãn 'packed' thật vào đặc trưng của giai đoạn 2.")

    # Kiểm tra cột bắt buộc và giá trị NaN/inf trước khi train
    required_cols = set(feats + [a.target, other, "group_id"])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise SystemExit(
            f"Lỗi thiếu cột trong {a.csv}: {missing_cols}\n"
            "Gợi ý: Kiểm tra lại tên cột trong features.csv và đồng bộ FEATURE_NAMES trong src/entropy_features.py."
        )

    if a.target == "packed" and "file_entropy" not in feats:
        raise SystemExit("Lỗi: Giai đoạn 1 cần cột 'file_entropy' cho mô hình đối chứng ngưỡng 7.0.")

    if df["group_id"].isna().any():
        raise SystemExit("Lỗi: Cột 'group_id' vẫn còn giá trị NaN. Hãy kiểm tra bước làm sạch dữ liệu.")

    X = df[feats].apply(pd.to_numeric, errors="coerce")
    bad_cols = [
        c for c in feats
        if X[c].isna().any() or np.isinf(X[c].to_numpy(dtype=float)).any()
    ]
    if bad_cols:
        raise SystemExit(
            f"Lỗi dữ liệu: Các cột sau chứa NaN hoặc giá trị vô cùng (inf): {bad_cols}\n"
            "Hãy xử lý sạch các giá trị này trong bước tiền xử lý (features.csv) trước khi huấn luyện."
        )

    y = df[a.target].astype(int)
    g = df["group_id"]

    # 1. Chia theo nhóm, test giữ riêng
    gss = GroupShuffleSplit(n_splits=1, test_size=a.test_size, random_state=SEED)
    dev_idx, test_idx = next(gss.split(X, y, g))
    X_dev, y_dev, g_dev = X.iloc[dev_idx], y.iloc[dev_idx], g.iloc[dev_idx]
    X_te, y_te = X.iloc[test_idx], y.iloc[test_idx]
    assert not (set(g.iloc[dev_idx]) & set(g.iloc[test_idx])), "Nhóm bị rò giữa train và test"

    base_name = "threshold_7.0" if a.target == "packed" else "majority_class"
    base_model = ThresholdBaseline() if a.target == "packed" else DummyClassifier(strategy="most_frequent")
    models = {
        base_name: base_model,
        "decision_tree_depth3": DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    }

    # 2. Validation bằng GroupKFold trong phần dev
    n_splits = min(5, g_dev.nunique())
    cv = GroupKFold(n_splits=n_splits)
    val = {}
    for name, model in models.items():
        scores = []
        for tr, va in cv.split(X_dev, y_dev, g_dev):
            model.fit(X_dev.iloc[tr], y_dev.iloc[tr])
            scores.append(f1_score(y_dev.iloc[va], model.predict(X_dev.iloc[va]), zero_division=0))
        val[name] = {
            "f1_mean": float(pd.Series(scores).mean()),
            "f1_std": float(pd.Series(scores).std()),
        }
        print(f"validation {name}: F1 = {val[name]['f1_mean']:.4f} ± {val[name]['f1_std']:.4f}")

    # 3. Test đúng một lần, sau khi huấn luyện lại trên toàn bộ dev
    report = {
        "target": a.target,
        "features": feats,
        "validation": val,
        "test": {},
        "n_dev": int(len(dev_idx)),
        "n_test": int(len(test_idx)),
    }
    for name, model in models.items():
        model.fit(X_dev, y_dev)
        t0 = time.perf_counter()
        pred = model.predict(X_te)
        dt = time.perf_counter() - t0
        res = {
            "all": metrics(y_te, pred),
            "predict_seconds": dt,
            "predict_ms_per_file": 1000 * dt / max(len(X_te), 1),
        }
        strata_names = {0: "benign", 1: "malware"} if a.target == "packed" else {0: "unpacked", 1: "packed"}
        for strata_val in sorted(df[other].unique()):
            mask = (df[other].iloc[test_idx] == strata_val).to_numpy()
            if mask.any():
                res["strata_" + strata_names[int(strata_val)]] = metrics(y_te.iloc[mask], pred[mask])
        report["test"][name] = res

        pd.DataFrame(
            {
                "path": df["path"].iloc[test_idx].to_numpy() if "path" in df.columns else test_idx,
                "y_true": y_te.to_numpy(),
                "y_pred": pred,
                "strata_" + other: df[other].iloc[test_idx].to_numpy(),
            }
        ).to_csv(os.path.join(a.out, f"predictions_{name}.csv"), index=False, encoding="utf-8")

        if name not in ("threshold_7.0", "majority_class"):
            joblib.dump(model, os.path.join(a.out, f"{name}.joblib"))

    # Lưu danh sách đặc trưng theo đúng thứ tự lúc train để demo/app.py đối chiếu
    with open(os.path.join(a.out, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(feats, f, indent=2, ensure_ascii=False)

    # Ngưỡng mà cây đã học (để so sánh với ngưỡng viết tay)
    with open(os.path.join(a.out, "tree_rules.txt"), "w", encoding="utf-8") as f:
        f.write(export_text(models["decision_tree_depth3"], feature_names=feats))

    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for name, r in report["test"].items():
        m = r["all"]
        f1_str = f"{m['f1']:.4f}" if m["f1"] is not None else "None"
        print(f"TEST {name}: acc={m['accuracy']:.4f} F1={f1_str} FP={m['FP']} FN={m['FN']}")


if __name__ == "__main__":
    main()