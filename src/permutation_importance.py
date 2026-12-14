
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

SEED = 42

CSV_PATH = "../data/processed/features.csv"
MODEL_PATH = "../results_malicious_headers/random_forest.joblib"
FEATURES_PATH = "../results_malicious_headers/feature_names.json"
OUTPUT_PATH = "../results_malicious_headers/permutation_importance.csv"

# 1. Đọc dữ liệu, mô hình và danh sách đặc trưng
df = pd.read_csv(CSV_PATH)
model = joblib.load(MODEL_PATH)

with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    features = json.load(f)

target = "malicious"

# 2. Tạo lại cách chia train/test theo group_id
X = df[features].apply(pd.to_numeric, errors="raise")
y = df[target].astype(int)
groups = df["group_id"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED,
)
dev_idx, test_idx = next(splitter.split(X, y, groups))

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

# 3. Kiểm tra mô hình có đúng với danh sách đặc trưng không
if list(model.feature_names_in_) != features:
    raise ValueError(
        "Thứ tự đặc trưng trong model không khớp feature_names.json"
    )

# 4. Đo F1 ban đầu
baseline_pred = model.predict(X_test)
baseline_f1 = f1_score(y_test, baseline_pred, zero_division=0)

print(f"Số mẫu test: {len(X_test)}")
print(f"F1 ban đầu: {baseline_f1:.4f}")

# 5. Xáo trộn từng đặc trưng nhiều lần
result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1",
    n_repeats=30,
    random_state=SEED,
    n_jobs=-1,
)

# 6. Lưu kết quả
table = pd.DataFrame({
    "feature": features,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std,
})

table = table.sort_values("importance_mean", ascending=False)
table.to_csv(OUTPUT_PATH, index=False)

print("\nPERMUTATION IMPORTANCE")
print("-" * 70)

for _, row in table.iterrows():
    print(
        f"{row['feature']:40} "
        f"{row['importance_mean']:+.4f} "
        f"+/- {row['importance_std']:.4f}"
    )

print("-" * 70)
print(f"Đã lưu kết quả: {OUTPUT_PATH}")
