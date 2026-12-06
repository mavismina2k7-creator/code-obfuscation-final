"""
entropy_features.py - Hàm tính đặc trưng entropy, DÙNG CHUNG cho huấn luyện và demo.

Chỉ ĐỌC byte của tệp, không bao giờ chạy tệp. An toàn cho cả Mac, Linux lẫn Windows.

Entropy Shannon (bit/byte): H = -sum(p_i * log2 p_i), i = 0..255, trong khoảng 0..8.
 - 0  : mọi byte giống nhau
 - ~8 : byte phân bố gần đều (dữ liệu nén/mã hóa, ví dụ code đã pack bằng UPX)

Không dùng tên section (ví dụ "UPX0") làm đặc trưng: đó là dấu hiệu của packer,
không phải entropy, và sẽ khiến mô hình học lối tắt.

LƯU Ý ĐỒNG BỘ SCHEMA:
Nếu bảng Packware không có sẵn một số cột (ví dụ nhóm cửa sổ trượt win_*),
cập nhật danh sách FEATURE_NAMES bên dưới về đúng tập giao các cột chung
để train_eval.py và demo/app.py khớp 100%.
"""
import sys

import numpy as np

try:
    import pefile
except ImportError:  # chỉ cần khi phân tích PE
    pefile = None

WINDOW = 1024  # kích thước cửa sổ (byte) cho entropy cục bộ

FEATURE_NAMES = [
    "file_size",
    "file_entropy",
    "win_mean",
    "win_std",
    "win_max",
    "win_frac_gt7",
    "is_pe",
    "n_sections",
    "sec_ent_max",
    "sec_ent_min",
    "sec_ent_mean",
    "sec_ent_weighted",
    "sec_frac_gt7",
    "exec_sec_entropy",
]


def shannon_entropy(data: bytes) -> float:
    """Entropy Shannon của một chuỗi byte, đơn vị bit/byte (0..8)."""
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def window_entropies(data: bytes, window: int = WINDOW):
    """Entropy từng cửa sổ liên tiếp (bỏ phần dư nhỏ ở cuối nếu có >= 1 cửa sổ đầy đủ)."""
    n = len(data)
    if n == 0:
        return []
    if n < window:
        return [shannon_entropy(data)]
    return [shannon_entropy(data[i:i + window]) for i in range(0, n - window + 1, window)]


def _section_features(data: bytes):
    """Đặc trưng entropy theo section của tệp PE. Trả về None nếu không đọc được PE."""
    if pefile is None:
        return None
    try:
        pe = pefile.PE(data=data, fast_load=True)
    except Exception:
        return None

    ents, sizes, exec_ents = [], [], []
    try:
        for s in pe.sections:
            raw = s.get_data()
            if len(raw) == 0:
                continue
            e = shannon_entropy(raw)
            ents.append(e)
            sizes.append(len(raw))
            if s.Characteristics & 0x20000000:  # IMAGE_SCN_MEM_EXECUTE
                exec_ents.append(e)
    finally:
        pe.close()

    if not ents:
        return None

    ents_a = np.array(ents, dtype=float)
    sizes_a = np.array(sizes, dtype=float)
    return {
        "n_sections": len(ents),
        "sec_ent_max": float(ents_a.max()),
        "sec_ent_min": float(ents_a.min()),
        "sec_ent_mean": float(ents_a.mean()),
        "sec_ent_weighted": float((ents_a * sizes_a).sum() / sizes_a.sum()),
        "sec_frac_gt7": float((ents_a > 7.0).mean()),
        "exec_sec_entropy": float(max(exec_ents)) if exec_ents else float(ents_a.max()),
    }


def extract_features(data: bytes) -> dict:
    """Trả về dict đủ các khoá trong FEATURE_NAMES. Tệp không phải PE: đặc trưng section = 0, is_pe = 0."""
    w = np.array(window_entropies(data), dtype=float) if data else np.array([0.0])
    feats = {
        "file_size": len(data),
        "file_entropy": shannon_entropy(data),
        "win_mean": float(w.mean()),
        "win_std": float(w.std()),
        "win_max": float(w.max()),
        "win_frac_gt7": float((w > 7.0).mean()),
        "is_pe": 0,
        "n_sections": 0,
        "sec_ent_max": 0.0,
        "sec_ent_min": 0.0,
        "sec_ent_mean": 0.0,
        "sec_ent_weighted": 0.0,
        "sec_frac_gt7": 0.0,
        "exec_sec_entropy": 0.0,
    }
    sec = _section_features(data)
    if sec is not None:
        feats["is_pe"] = 1
        feats.update(sec)
    return feats


def extract_file(path: str) -> dict:
    with open(path, "rb") as f:
        return extract_features(f.read())


if __name__ == "__main__":
    # Dùng thử: python src/entropy_features.py <tệp1> <tệp2> ...
    for p in sys.argv[1:]:
        print(p, extract_file(p))