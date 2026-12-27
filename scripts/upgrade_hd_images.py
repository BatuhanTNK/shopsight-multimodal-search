"""Upgrade ShopSight's 240 catalog photos from 60x80 thumbnails to crisp 420x560 HD JPGs.

Downloads only the 240 selected product IDs individually from Kaggle's full-resolution
dataset `paramaggarwal/fashion-product-images-dataset` (1800x2400 studio photos), optimizes
each to crisp 420x560 progressive JPEG, recomputes accurate foreground RGB, and orders
catalog.json round-robin across all 12 articleType categories.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from kaggle.api.kaggle_api_extended import KaggleApi
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_DIR = PROJECT_ROOT / "frontend" / "public" / "catalog"
IMAGES_DIR = CATALOG_DIR / "images"
CATALOG_JSON = CATALOG_DIR / "catalog.json"

HD_DATASET = "paramaggarwal/fashion-product-images-dataset"
MAX_SIZE = (420, 560)
JPEG_QUALITY = 84
MAX_WORKERS = 2
MIN_HD_WIDTH = 300

CATEGORY_ORDER = [
    "Shirts",
    "Sports Shoes",
    "Dresses",
    "Watches",
    "Jackets",
    "Handbags",
    "Jeans",
    "Sunglasses",
    "Casual Shoes",
    "Backpacks",
    "Tshirts",
    "Sandals",
]


def _load_image_from_download_dir(folder: Path, item_id: str) -> Image.Image | None:
    matches = [p for p in folder.rglob(f"*{item_id}*") if p.is_file()]
    if not matches:
        return None
    fpath = matches[0]
    if zipfile.is_zipfile(fpath):
        with zipfile.ZipFile(fpath) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
            if not names:
                return None
            with zf.open(names[0]) as fh:
                return Image.open(fh).convert("RGB")
    return Image.open(fpath).convert("RGB")


def _extract_rgb(img: Image.Image) -> list[int]:
    small = img.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    mask = arr.mean(axis=2) < 242
    pixels = arr[mask] if int(mask.sum()) > 40 else arr.reshape(-1, 3)
    mean = np.clip(np.round(pixels.mean(axis=0)), 0, 255).astype(int)
    return [int(mean[0]), int(mean[1]), int(mean[2])]


def _is_already_hd(item_id: str) -> tuple[bool, tuple[int, int] | None]:
    p = IMAGES_DIR / f"{item_id}.jpg"
    if not p.exists():
        return False, None
    try:
        with Image.open(p) as im:
            if im.width >= MIN_HD_WIDTH:
                return True, im.size
    except Exception:
        pass
    return False, None


def _fetch_one(item: dict, api: KaggleApi, temp_root: Path) -> tuple[str, bool, tuple[int, int] | None, list[int] | None]:
    item_id = str(item["id"])
    already_hd, existing_sz = _is_already_hd(item_id)
    if already_hd:
        return item_id, True, existing_sz, None

    item_tmp = temp_root / item_id
    item_tmp.mkdir(parents=True, exist_ok=True)
    remote_path = f"fashion-dataset/fashion-dataset/images/{item_id}.jpg"
    for attempt in range(4):
        try:
            time.sleep(0.35)
            api.dataset_download_file(HD_DATASET, remote_path, path=str(item_tmp), quiet=True, force=True)
            img = _load_image_from_download_dir(item_tmp, item_id)
            if img is None:
                continue
            rgb = _extract_rgb(img)
            img.thumbnail(MAX_SIZE, Image.Resampling.LANCZOS)
            out_path = IMAGES_DIR / f"{item_id}.jpg"
            img.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
            shutil.rmtree(item_tmp, ignore_errors=True)
            return item_id, True, img.size, rgb
        except Exception as exc:
            err_msg = str(exc)
            if "429" in err_msg or "Too Many" in err_msg:
                time.sleep(2.5 * (attempt + 1))
            elif "404" in err_msg:
                break
            else:
                time.sleep(1.5 * (attempt + 1))
    shutil.rmtree(item_tmp, ignore_errors=True)
    return item_id, False, None, None


def reorder_round_robin(items: list[dict]) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for item in items:
        buckets.setdefault(item.get("articleType", "Other"), []).append(item)

    ordered_cats = [c for c in CATEGORY_ORDER if c in buckets] + sorted(
        c for c in buckets if c not in CATEGORY_ORDER
    )
    out: list[dict] = []
    idx = 0
    while True:
        added = False
        for cat in ordered_cats:
            if idx < len(buckets[cat]):
                out.append(buckets[cat][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def main() -> None:
    items: list[dict] = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    api = KaggleApi()
    api.authenticate()

    temp_root = Path(tempfile.mkdtemp(prefix="shopsight_hd_"))
    upgraded = 0
    failed_ids: list[str] = []
    rgb_by_id: dict[str, list[int]] = {}
    sizes: list[tuple[int, int]] = []

    print(f"Downloading & optimizing {len(items)} HD images from {HD_DATASET} (workers={MAX_WORKERS})...", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futs = [pool.submit(_fetch_one, item, api, temp_root) for item in items]
            done = 0
            for fut in as_completed(futs):
                item_id, ok, sz, rgb = fut.result()
                done += 1
                if ok and sz and rgb:
                    upgraded += 1
                    sizes.append(sz)
                    rgb_by_id[item_id] = rgb
                else:
                    failed_ids.append(item_id)
                if done % 30 == 0 or done == len(items):
                    print(f"  Progress: {done}/{len(items)} (HD OK: {upgraded}, failed: {len(failed_ids)})", flush=True)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    # Update RGB from HD photos and reorder round-robin across 12 categories
    for item in items:
        item_id = str(item["id"])
        if item_id in rgb_by_id:
            item["rgb"] = rgb_by_id[item_id]

    reordered = reorder_round_robin(items)
    CATALOG_JSON.write_text(json.dumps(reordered, indent=2, ensure_ascii=False), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in IMAGES_DIR.glob("*.jpg"))
    min_w = min(w for w, _ in sizes) if sizes else 0
    max_w = max(w for w, _ in sizes) if sizes else 0
    min_h = min(h for _, h in sizes) if sizes else 0
    max_h = max(h for _, h in sizes) if sizes else 0
    print(f"HD_UPGRADED={upgraded}/{len(items)} | FAILED={len(failed_ids)}", flush=True)
    if failed_ids:
        print(f"FAILED_IDS={failed_ids[:20]}", flush=True)
    print(f"DIMENSIONS_RANGE={min_w}x{min_h} .. {max_w}x{max_h}", flush=True)
    print(f"TOTAL_IMAGES_MB={total_bytes / (1024 * 1024):.2f}", flush=True)
    print("FIRST_12_CATEGORIES=" + str([x["articleType"] for x in reordered[:12]]), flush=True)


if __name__ == "__main__":
    main()
