"""
build_feature_table.py - Quét nhiều tệp nhị phân LÀNH TÍNH trên đĩa và ghi bảng đặc trưng (CSV).

LƯU Ý QUAN TRỌNG:
- Chỉ dùng cho tập mẫu sạch tự biên dịch/tự dựng (ví dụ tạo bảng kiểm thử hoặc phục vụ Demo).
- KHÔNG dùng script này cho tập 2.000 mẫu Packware (vì Packware đã có sẵn bảng đặc trưng .pickle
  và nhóm tuyệt đối không tải file thực thi mã độc về máy).

Manifest (CSV) cần các cột:
 path      : đường dẫn tới tệp LÀNH TÍNH
 packed    : 1 nếu đã pack (nhãn do cách xây dựng, KHÔNG gán bằng ngưỡng entropy), 0 nếu không
 group_id  : mã chương trình gốc; mọi biến thể của cùng một chương trình dùng cùng group_id
 malicious : (tuỳ chọn) 0/1, mặc định 0

Ví dụ lệnh:
 python src/build_feature_table.py manifest.csv features_benign.csv
"""
import sys

import pandas as pd

from entropy_features import extract_file


def main(manifest_csv: str, out_csv: str) -> None:
    m = pd.read_csv(manifest_csv)
    for col in ("path", "packed", "group_id"):
        if col not in m.columns:
            sys.exit(f"Thiếu cột '{col}' trong manifest")
    if "malicious" not in m.columns:
        m["malicious"] = 0

    rows = []
    for i, r in m.iterrows():
        try:
            f = extract_file(r["path"])
        except OSError as e:
            print(f"Bỏ qua {r['path']}: {e}")
            continue
        f.update(
            path=r["path"],
            packed=int(r["packed"]),
            group_id=r["group_id"],
            malicious=int(r["malicious"]),
        )
        rows.append(f)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(m)}")

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Đã ghi {len(rows)} dòng vào {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])