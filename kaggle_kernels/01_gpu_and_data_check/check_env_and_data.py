"""ShopSight environment, GPU benchmark, and dataset integrity check for Kaggle."""

import importlib.util
import json
import os
import platform
import time
from pathlib import Path

import pandas as pd


def get_system_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        pass
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        return None


def inspect_packages(names: list[str]) -> dict[str, dict]:
    results = {}
    for name in names:
        spec = importlib.util.find_spec(name)
        if spec is None:
            results[name] = {"installed": False, "version": None}
            continue
        version = None
        try:
            mod = __import__(name)
            version = getattr(mod, "__version__", None)
        except Exception as exc:
            version = f"error:{type(exc).__name__}"
        results[name] = {"installed": True, "version": str(version) if version else "unknown"}
    return results


def inspect_gpu() -> dict:
    info: dict = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_build": None,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "matmul_4096_fp32_ms": None,
    }
    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            count = torch.cuda.device_count()
            info["device_count"] = count
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            # Quick GPU compute benchmark (4096 x 4096 float32 matmul)
            a = torch.randn(4096, 4096, device="cuda:0", dtype=torch.float32)
            b = torch.randn(4096, 4096, device="cuda:0", dtype=torch.float32)
            _ = a @ b
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                _ = a @ b
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0 / 5.0
            info["matmul_4096_fp32_ms"] = round(elapsed_ms, 2)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def inspect_dataset() -> dict:
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        return {"found": False, "error": "/kaggle/input directory does not exist"}

    styles_matches = sorted(input_root.rglob("styles.csv"))
    if not styles_matches:
        top_entries = [str(p) for p in sorted(input_root.iterdir())]
        return {"found": False, "error": "styles.csv not found", "input_entries": top_entries}

    # Prefer the shallowest styles.csv match if multiple exist
    styles_path = min(styles_matches, key=lambda p: len(p.parts))
    dataset_dir = styles_path.parent
    images_dir = dataset_dir / "images"
    if not images_dir.exists():
        img_candidates = sorted(dataset_dir.rglob("images"))
        images_dir = img_candidates[0] if img_candidates else dataset_dir

    df = pd.read_csv(styles_path, on_bad_lines="skip")
    image_files = list(images_dir.glob("*.jpg"))
    image_ids = {p.stem for p in image_files}

    id_series = df["id"].astype(str) if "id" in df.columns else pd.Series([], dtype=str)
    matched_rows = int(id_series.isin(image_ids).sum())

    top_counts = {}
    for col in ("masterCategory", "subCategory", "articleType", "baseColour"):
        if col in df.columns:
            top_counts[col] = {
                str(k): int(v) for k, v in df[col].value_counts(dropna=True).head(10).items()
            }

    return {
        "found": True,
        "styles_csv_path": str(styles_path),
        "images_dir_path": str(images_dir),
        "total_csv_rows": int(len(df)),
        "columns": list(df.columns),
        "total_jpg_files": int(len(image_files)),
        "matched_rows_with_image": matched_rows,
        "missing_image_rows": int(len(df) - matched_rows),
        "top_10_counts": top_counts,
        "sample_titles": [
            str(x) for x in df["productDisplayName"].dropna().head(5).tolist()
        ]
        if "productDisplayName" in df.columns
        else [],
    }


def main() -> None:
    report = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "system_ram_gb": get_system_ram_gb(),
        },
        "gpu": inspect_gpu(),
        "packages": inspect_packages(
            [
                "transformers",
                "timm",
                "open_clip",
                "faiss",
                "accelerate",
                "peft",
                "albumentations",
                "PIL",
                "sklearn",
            ]
        ),
        "dataset": inspect_dataset(),
    }

    output_path = Path("env_and_data_report.json")
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== SHOPSIGHT GPU & DATA CHECK SUMMARY ===")
    print(
        f"Python: {report['environment']['python_version']} | "
        f"CPU: {report['environment']['cpu_count']} | "
        f"RAM: {report['environment']['system_ram_gb']} GB"
    )
    gpu = report["gpu"]
    print(f"PyTorch: {gpu['torch_version']} | CUDA available: {gpu['cuda_available']} | Devices: {gpu['device_count']}")
    for d in gpu["devices"]:
        print(f"  GPU {d['index']}: {d['name']} ({d['vram_gb']} GB VRAM, cc {d['compute_capability']})")
    if gpu["matmul_4096_fp32_ms"] is not None:
        print(f"4096x4096 FP32 Matmul Avg: {gpu['matmul_4096_fp32_ms']} ms")

    ds = report["dataset"]
    print(f"Dataset found: {ds['found']}")
    if ds["found"]:
        print(
            f"  Rows: {ds['total_csv_rows']} | JPG files: {ds['total_jpg_files']} | "
            f"Matched: {ds['matched_rows_with_image']} | Missing images: {ds['missing_image_rows']}"
        )
    print(f"Saved report to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
