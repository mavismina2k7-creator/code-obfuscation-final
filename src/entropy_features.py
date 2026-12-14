"""
entropy_features.py - Trích xuất đặc trưng entropy và PE Header dùng chung cho huấn luyện/demo.

Chỉ đọc byte của tệp, không thực thi tệp.
Entropy Shannon (bit/byte): H = -sum(p_i * log2(p_i)), i = 0..255, thuộc [0, 8].

FEATURE_NAMES: 6 đặc trưng lõi dùng mặc định cho mô hình chính.
EXTRA_FEATURE_NAMES: 5 đặc trưng PE Header chỉ dùng khi yêu cầu --extra-features.
Các đặc trưng phụ win_*, is_pe, sec_ent_weighted, sec_frac_gt7 và
exec_sec_entropy vẫn được trả về để phục vụ demo/phân tích, nhưng không
nằm trong FEATURE_NAMES mặc định.
"""

import sys

import numpy as np

try:
    import pefile
except ImportError:  # pefile chỉ cần khi phân tích tệp PE
    pefile = None


WINDOW = 1024  # kích thước cửa sổ entropy cục bộ, tính bằng byte

# Sáu đặc trưng lõi phải khớp schema features.csv và mô hình chính.
FEATURE_NAMES = [
    "file_size",
    "file_entropy",
    "n_sections",
    "sec_ent_max",
    "sec_ent_min",
    "sec_ent_mean",
]

# Năm đặc trưng mở rộng, chỉ dùng khi train_eval.py nhận --extra-features.
EXTRA_FEATURE_NAMES = [
    "header_SizeOfCode",
    "header_SizeOfInitializedData",
    "header_SizeOfUninitializedData",
    "header_SizeOfImage",
    "header_AddressOfEntryPoint",
]


def shannon_entropy(data: bytes) -> float:
    """Tính entropy Shannon của chuỗi byte, đơn vị bit/byte, thuộc [0, 8]."""
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probabilities = counts[counts > 0] / len(data)
    return float(-(probabilities * np.log2(probabilities)).sum())


def window_entropies(data: bytes, window: int = WINDOW) -> list[float]:
    """Tính entropy trên các cửa sổ liên tiếp; bỏ cửa sổ cuối nếu không đủ độ dài."""
    if not data:
        return []
    if window <= 0:
        raise ValueError("window phải lớn hơn 0")
    if len(data) < window:
        return [shannon_entropy(data)]
    return [
        shannon_entropy(data[i:i + window])
        for i in range(0, len(data) - window + 1, window)
    ]


def _pe_features(data: bytes):
    """Trích xuất entropy section và 5 trường PE Optional Header trong một lần parse.

    Trả về None nếu không có pefile hoặc dữ liệu không đọc được như PE.
    Nếu đọc được PE nhưng không có section chứa dữ liệu, vẫn trả về Header
    và đặt các đặc trưng entropy section bằng 0.
    """
    if pefile is None:
        return None

    try:
        pe = pefile.PE(data=data, fast_load=True)
    except Exception:
        return None

    result = {
        "n_sections": 0,
        "sec_ent_max": 0.0,
        "sec_ent_min": 0.0,
        "sec_ent_mean": 0.0,
        "sec_ent_weighted": 0.0,
        "sec_frac_gt7": 0.0,
        "exec_sec_entropy": 0.0,
        "header_SizeOfCode": 0,
        "header_SizeOfInitializedData": 0,
        "header_SizeOfUninitializedData": 0,
        "header_SizeOfImage": 0,
        "header_AddressOfEntryPoint": 0,
    }

    try:
        optional_header = getattr(pe, "OPTIONAL_HEADER", None)
        if optional_header is not None:
            for attr in (
                "SizeOfCode",
                "SizeOfInitializedData",
                "SizeOfUninitializedData",
                "SizeOfImage",
                "AddressOfEntryPoint",
            ):
                result[f"header_{attr}"] = int(getattr(optional_header, attr, 0) or 0)

        entropies, sizes, executable_entropies = [], [], []
        for section in getattr(pe, "sections", []):
            raw = section.get_data()
            if not raw:
                continue
            entropy = shannon_entropy(raw)
            entropies.append(entropy)
            sizes.append(len(raw))
            if section.Characteristics & 0x20000000:  # IMAGE_SCN_MEM_EXECUTE
                executable_entropies.append(entropy)

        if entropies:
            entropies_a = np.asarray(entropies, dtype=float)
            sizes_a = np.asarray(sizes, dtype=float)
            result.update({
                "n_sections": len(entropies),
                "sec_ent_max": float(entropies_a.max()),
                "sec_ent_min": float(entropies_a.min()),
                "sec_ent_mean": float(entropies_a.mean()),
                "sec_ent_weighted": float((entropies_a * sizes_a).sum() / sizes_a.sum()),
                "sec_frac_gt7": float((entropies_a > 7.0).mean()),
                "exec_sec_entropy": float(max(executable_entropies)) if executable_entropies else 0.0,
            })
    except Exception:
        # Nếu phần section lỗi, vẫn giữ các giá trị Header đã đọc được.
        pass
    finally:
        try:
            pe.close()
        except Exception:
            pass

    return result


def extract_features(data: bytes) -> dict:
    """Trả về các đặc trưng lõi, mở rộng và phụ; tệp không phải PE nhận giá trị PE bằng 0."""
    window_values = np.asarray(window_entropies(data), dtype=float) if data else np.asarray([0.0])
    feats = {
        "file_size": len(data),
        "file_entropy": shannon_entropy(data),
        "win_mean": float(window_values.mean()),
        "win_std": float(window_values.std()),
        "win_max": float(window_values.max()),
        "win_frac_gt7": float((window_values > 7.0).mean()),
        "is_pe": 0,
        "n_sections": 0,
        "sec_ent_max": 0.0,
        "sec_ent_min": 0.0,
        "sec_ent_mean": 0.0,
        "sec_ent_weighted": 0.0,
        "sec_frac_gt7": 0.0,
        "exec_sec_entropy": 0.0,
        "header_SizeOfCode": 0,
        "header_SizeOfInitializedData": 0,
        "header_SizeOfUninitializedData": 0,
        "header_SizeOfImage": 0,
        "header_AddressOfEntryPoint": 0,
    }
    pe_feats = _pe_features(data)
    if pe_feats is not None:
        feats["is_pe"] = 1
        feats.update(pe_feats)
    return feats


def extract_file(path: str) -> dict:
    """Đọc tệp ở dạng nhị phân rồi trích xuất đặc trưng."""
    with open(path, "rb") as file_obj:
        return extract_features(file_obj.read())


if __name__ == "__main__":
    # Dùng thử: python src/entropy_features.py <tệp1> <tệp2> ...
    for file_path in sys.argv[1:]:
        print(file_path, extract_file(file_path))
