"""Extract 240 diverse real fashion e-commerce products & JPGs from Kaggle dataset.

Produces:
  - frontend/public/catalog/images/<id>.jpg
  - frontend/public/catalog/catalog.json

Pure CPU metadata/Pillow preprocessing (zero GPU required).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "frontend" / "public" / "catalog"
OUT_IMAGES = OUT_DIR / "images"
OUT_JSON = OUT_DIR / "catalog.json"

TARGET_ARTICLE_TYPES = [
    "Shirts",
    "Tshirts",
    "Jackets",
    "Dresses",
    "Jeans",
    "Sports Shoes",
    "Casual Shoes",
    "Watches",
    "Handbags",
    "Backpacks",
    "Sunglasses",
    "Sandals",
]
PER_CATEGORY = 20
SEED = 42

POPULAR_BRANDS = (
    "nike",
    "adidas",
    "puma",
    "polo",
    "wrangler",
    "levi",
    "titan",
    "fossil",
    "casio",
    "ray-ban",
    "tommy",
    "calvin",
    "mango",
    "vero moda",
    "forever 21",
    "jack & jones",
    "superdry",
    "reebok",
    "converse",
    "fastrack",
)


def clean_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def extract_foreground_rgb(image_path: Path) -> list[int]:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize((48, 48))
        arr = np.asarray(rgb, dtype=np.float32)
        mask = arr.mean(axis=2) < 242
        pixels = arr[mask] if int(mask.sum()) > 30 else arr.reshape(-1, 3)
        mean = np.clip(np.round(pixels.mean(axis=0)), 0, 255).astype(int)
        return [int(mean[0]), int(mean[1]), int(mean[2])]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/build_real_catalog.py <raw_kaggle_dataset_dir>")

    raw_dir = Path(sys.argv[1])
    styles_matches = sorted(raw_dir.rglob("styles.csv"))
    if not styles_matches:
        raise FileNotFoundError(f"Could not find styles.csv under {raw_dir}")
    styles_path = min(styles_matches, key=lambda p: len(p.parts))
    dataset_dir = styles_path.parent
    images_dir = dataset_dir / "images"
    if not images_dir.exists():
        img_candidates = sorted(dataset_dir.rglob("images"))
        if not img_candidates:
            raise FileNotFoundError(f"Could not find images dir under {dataset_dir}")
        images_dir = img_candidates[0]

    print(f"Reading {styles_path} | images: {images_dir}")
    df = pd.read_csv(styles_path, on_bad_lines="skip")
    df["id"] = df["id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    for col in (
        "gender",
        "masterCategory",
        "subCategory",
        "articleType",
        "baseColour",
        "season",
        "usage",
        "productDisplayName",
    ):
        df[col] = df[col].map(clean_str) if col in df.columns else ""

    existing_ids = {p.stem for p in images_dir.glob("*.jpg")}
    df = df.loc[df["id"].isin(existing_ids)].copy()
    df = df.loc[
        (df["productDisplayName"] != "")
        & (df["articleType"] != "")
        & (df["baseColour"] != "")
        & (df["masterCategory"] != "")
        & (df["gender"] != "")
    ].copy()

    # Score rows to prioritize recognizable e-commerce brands
    def brand_score(title: str) -> int:
        low = title.lower()
        return 1 if any(b in low for b in POPULAR_BRANDS) else 0

    df["brand_priority"] = df["productDisplayName"].map(brand_score)
    rng = np.random.default_rng(SEED)

    selected_rows = []
    for art_type in TARGET_ARTICLE_TYPES:
        subset = df.loc[df["articleType"] == art_type].copy()
        if subset.empty:
            print(f"Warning: no rows for articleType={art_type}")
            continue
        subset["rand"] = rng.random(len(subset))
        # Prioritize popular brands and colour diversity (up to 3 items per colour in first pass)
        subset = subset.sort_values(by=["brand_priority", "rand"], ascending=[False, True])
        chosen = []
        seen_colours: dict[str, int] = {}
        seen_titles: set[str] = set()
        for row in subset.to_dict(orient="records"):
            title_key = row["productDisplayName"].lower()
            if title_key in seen_titles:
                continue
            col = row["baseColour"]
            if seen_colours.get(col, 0) >= 3:
                continue
            chosen.append(row)
            seen_colours[col] = seen_colours.get(col, 0) + 1
            seen_titles.add(title_key)
            if len(chosen) >= PER_CATEGORY:
                break
        if len(chosen) < PER_CATEGORY:
            used_ids = {r["id"] for r in chosen}
            for row in subset.to_dict(orient="records"):
                if row["id"] in used_ids:
                    continue
                title_key = row["productDisplayName"].lower()
                if title_key in seen_titles:
                    continue
                chosen.append(row)
                used_ids.add(row["id"])
                seen_titles.add(title_key)
                if len(chosen) >= PER_CATEGORY:
                    break
        print(f"  {art_type}: selected {len(chosen)} products")
        selected_rows.extend(chosen)

    if OUT_IMAGES.exists():
        shutil.rmtree(OUT_IMAGES)
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)

    catalog = []
    total_bytes = 0
    for row in selected_rows:
        item_id = row["id"]
        src_img = images_dir / f"{item_id}.jpg"
        dst_img = OUT_IMAGES / f"{item_id}.jpg"
        shutil.copy2(src_img, dst_img)
        total_bytes += dst_img.stat().st_size
        rgb = extract_foreground_rgb(dst_img)
        catalog.append(
            {
                "id": item_id,
                "title": row["productDisplayName"],
                "gender": row["gender"],
                "masterCategory": row["masterCategory"],
                "subCategory": row["subCategory"],
                "articleType": row["articleType"],
                "baseColour": row["baseColour"],
                "usage": row["usage"] or "Casual",
                "season": row["season"] or "All Season",
                "image_url": f"./catalog/images/{item_id}.jpg",
                "rgb": rgb,
            }
        )

    # Shuffle deterministically so initial grid shows diverse categories nicely,
    # while keeping a great navy shirt / sneakers / dress mix up front
    OUT_JSON.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    json_kb = OUT_JSON.stat().st_size / 1024
    imgs_mb = total_bytes / (1024 * 1024)
    print(f"Wrote {len(catalog)} products to {OUT_JSON} ({json_kb:.1f} KB)")
    print(f"Copied {len(catalog)} real JPGs to {OUT_IMAGES} ({imgs_mb:.2f} MB total)")


if __name__ == "__main__":
    main()
