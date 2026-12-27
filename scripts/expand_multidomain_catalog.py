"""Expand ShopSight catalog from fashion-only to Multi-Domain E-Commerce (CPU-only).

Adds real HD product photography & metadata from Kaggle `lokeshparab/amazon-products-dataset`
across 3 new domains alongside the existing 123 HD fashion products:
  - Electronics: Headphones, Speakers, Cameras, Smart Devices
  - Home & Kitchen: Kitchen Appliances, Home Decor
  - Beauty & Care: Skincare, Makeup & Fragrance

Idempotent: preserves all existing Fashion items (non-`amz_` IDs), drops any previous
`amz_*` items/images, downloads fresh validated HD images into
`frontend/public/catalog/images/amz_<sha1>.jpg`, and rewrites
`frontend/public/catalog/catalog.json` in round-robin multi-domain order.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import kaggle
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_DIR = PROJECT_ROOT / "frontend" / "public" / "catalog"
IMAGES_DIR = CATALOG_DIR / "images"
CATALOG_JSON = CATALOG_DIR / "catalog.json"

DATASET_REF = "lokeshparab/amazon-products-dataset"
MAX_SIDE = 560
JPEG_QUALITY = 84
MIN_MAX_SIDE = 450
MIN_MIN_SIDE = 240
MIN_ASPECT = 0.42
MAX_ASPECT = 2.30
MIN_STD = 8.0
SEED = 42

COLOUR_RGB_REF: dict[str, tuple[int, int, int]] = {
    "Navy Blue": (29, 45, 80),
    "Black": (24, 24, 27),
    "White": (242, 242, 240),
    "Red": (185, 38, 46),
    "Green": (38, 128, 72),
    "Olive": (78, 97, 62),
    "Beige": (214, 196, 168),
    "Cream": (235, 224, 200),
    "Grey": (118, 122, 130),
    "Blue": (47, 102, 179),
    "Silver": (188, 194, 204),
    "Brown": (122, 82, 54),
    "Pink": (219, 112, 147),
    "Purple": (118, 66, 156),
    "Yellow": (224, 190, 52),
    "Orange": (224, 118, 42),
    "Maroon": (112, 31, 48),
    "Gold": (198, 162, 64),
    "Tan": (176, 134, 92),
}

# Explicit colour keyword matching (checked longest-first)
COLOUR_PATTERNS: list[tuple[str, str]] = [
    ("rose gold", "Pink"),
    ("navy blue", "Navy Blue"),
    ("off white", "White"),
    ("space grey", "Grey"),
    ("space gray", "Grey"),
    ("midnight black", "Black"),
    ("matte black", "Black"),
    ("dark blue", "Navy Blue"),
    ("light blue", "Blue"),
    ("charcoal", "Grey"),
    ("black", "Black"),
    ("white", "White"),
    ("silver", "Silver"),
    ("gold", "Gold"),
    ("golden", "Gold"),
    ("navy", "Navy Blue"),
    ("blue", "Blue"),
    ("red", "Red"),
    ("maroon", "Maroon"),
    ("green", "Green"),
    ("olive", "Olive"),
    ("pink", "Pink"),
    ("grey", "Grey"),
    ("gray", "Grey"),
    ("brown", "Brown"),
    ("purple", "Purple"),
    ("violet", "Purple"),
    ("yellow", "Yellow"),
    ("orange", "Orange"),
    ("beige", "Beige"),
    ("cream", "Cream"),
    ("tan", "Tan"),
]

DOMAIN_ORDER = ["Electronics", "Fashion", "Home & Kitchen", "Beauty & Care"]

CATEGORY_SPECS: list[dict[str, Any]] = [
    {
        "files": ["Headphones.csv"],
        "target": 12,
        "domain": "Electronics",
        "masterCategory": "Electronics",
        "subCategory": "Audio",
        "articleType": "Headphones",
        "usage": "Tech",
        "pos": ["headphone", "earphone", "earbud", "airdopes", "buds", "headset", "neckband"],
        "neg": ["case", "cover", "pouch", "cable", "adapter", "pad", "cushion", "stand", "splitter", "hook", "tip"],
    },
    {
        "files": ["Speakers.csv"],
        "target": 10,
        "domain": "Electronics",
        "masterCategory": "Electronics",
        "subCategory": "Audio",
        "articleType": "Speakers",
        "usage": "Tech",
        "pos": ["speaker", "soundbar", "echo dot", "alexa", "bluetooth speaker", "home theatre"],
        "neg": ["cable", "wire", "stand", "mount", "cover", "bag", "remote", "adapter", "microphone only"],
    },
    {
        "files": ["Cameras.csv"],
        "target": 10,
        "domain": "Electronics",
        "masterCategory": "Electronics",
        "subCategory": "Photography",
        "articleType": "Cameras",
        "usage": "Tech",
        "pos": ["camera", "dslr", "mirrorless", "instax", "action camera", "webcam", "cctv", "gopro"],
        "neg": [
            "microsd", "sdxc", "memory card", "sd card", "strap", "bag", "battery", "tripod",
            "cable", "lens cap", "filter", "screen protector", "cleaning", "mount", "case", "cover",
            "ring light", "charger", "card reader", "pen drive",
        ],
    },
    {
        "files": ["All Electronics.csv"],
        "target": 12,
        "domain": "Electronics",
        "masterCategory": "Electronics",
        "subCategory": "Computers & Smart Tech",
        "articleType": "Smart Devices",
        "usage": "Tech",
        "pos": [
            "smartwatch", "smart watch", "keyboard", "mouse", "tablet", "router",
            "power bank", "laptop", "monitor", "kindle", "fire tv",
        ],
        "neg": [
            "case", "cover", "tempered", "screen guard", "cable", "adapter",
            "sticker", "skin", "pen drive", "microsd", "sdxc", "sleeve", "stand", "pad",
        ],
    },
    {
        "files": ["Kitchen and Home Appliances.csv"],
        "target": 12,
        "domain": "Home & Kitchen",
        "masterCategory": "Home & Kitchen",
        "subCategory": "Kitchen Appliances",
        "articleType": "Kitchen Appliances",
        "usage": "Home",
        "pos": [
            "kettle", "coffee", "espresso", "blender", "mixer", "grinder",
            "air fryer", "toaster", "induction", "juicer", "sandwich maker", "rice cooker",
        ],
        "neg": ["jar only", "spare", "blade", "gasket", "filter paper", "cover", "brush", "stand", "mat", "scale"],
    },
    {
        "files": ["Home Dcor.csv", "Furniture.csv"],
        "target": 10,
        "domain": "Home & Kitchen",
        "masterCategory": "Home & Kitchen",
        "subCategory": "Home & Furniture",
        "articleType": "Home Decor",
        "usage": "Home",
        "pos": ["lamp", "clock", "chair", "desk", "table", "vase", "mirror", "shelf", "stool", "candle", "planter"],
        "neg": ["sticker", "cover", "sheet", "cloth", "refill", "bulb only", "screw", "hook", "knob", "runner", "decal"],
    },
    {
        "files": ["Luxury Beauty.csv", "Beauty and Grooming.csv"],
        "target": 10,
        "domain": "Beauty & Care",
        "masterCategory": "Beauty & Care",
        "subCategory": "Skincare",
        "articleType": "Skincare",
        "usage": "Beauty",
        "pos": [
            "serum", "cream", "moisturizer", "cleanser", "face wash",
            "sunscreen", "lotion", "toner", "oil", "conditioner", "shampoo",
        ],
        "neg": ["refill", "sachet", "combo pack of 6", "brush", "sponge", "wipe", "razor", "trimmer"],
    },
    {
        "files": ["Make-up.csv", "Luxury Beauty.csv"],
        "target": 10,
        "domain": "Beauty & Care",
        "masterCategory": "Beauty & Care",
        "subCategory": "Makeup & Fragrance",
        "articleType": "Makeup & Fragrance",
        "usage": "Beauty",
        "pos": [
            "lipstick", "foundation", "perfume", "eau de", "fragrance", "mascara",
            "eyeshadow", "blush", "palette", "primer", "nail", "lip gloss", "parfum",
        ],
        "neg": ["brush", "sponge", "remover", "bag", "pouch", "organizer", "mirror", "sharpener"],
    },
    {
        "files": ["Wallets.csv"],
        "target": 12,
        "domain": "Fashion",
        "masterCategory": "Accessories",
        "subCategory": "Wallets",
        "articleType": "Wallets",
        "usage": "Casual",
        "pos": ["wallet", "card holder", "bifold", "trifold", "leather wallet", "rfid"],
        "neg": ["phone case", "cover", "chain only", "box only", "combo of 5", "belt only", "watch", "clutch bag", "backpack"],
    },
]


def download_csv(api: kaggle.KaggleApi, fname: str, dest_dir: Path) -> Path:
    target = dest_dir / fname
    if target.exists():
        return target
    api.dataset_download_file(DATASET_REF, fname, path=str(dest_dir), quiet=True)
    if target.exists():
        return target
    zip_path = dest_dir / f"{fname}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
    if not target.exists():
        # Handle sanitized names if Kaggle API altered spaces
        candidates = list(dest_dir.glob("*.csv"))
        match = next((p for p in candidates if p.name.lower() == fname.lower()), None)
        if match:
            return match
        raise FileNotFoundError(f"Could not find downloaded CSV {fname} in {dest_dir}; got {candidates}")
    return target


def normalize_amazon_image_url(url: str) -> str:
    cleaned = re.sub(r"/W/IMAGERENDERING_[^/]+", "", url.strip())
    for token in ("_AC_UL320_", "_UL320_", "_UX320_", "_SX300_", "_SY300_", "_AC_UY218_", "_AC_SR320,320_"):
        cleaned = cleaned.replace(token, "_AC_SL800_")
    return cleaned


def clean_title(raw_name: str) -> str:
    text = re.sub(r"\s+", " ", str(raw_name)).strip()
    # Strip trailing parenthetical spam like (Black) or (Set of 2) if very long
    if len(text) > 55:
        text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    parts = re.split(r"\s*\|\s*|\s+-\s+|,\s+|\s+with\s+|\s+for\s+", text, flags=re.IGNORECASE)
    parts = [p.strip(" ,-|") for p in parts if p.strip(" ,-|")]
    if not parts:
        return text[:68].strip()
    title = parts[0]
    if len(title) < 28 and len(parts) >= 2:
        candidate = f"{title} {parts[1]}"
        if len(candidate) <= 68:
            title = candidate
    if len(title) > 68:
        title = title[:65].rsplit(" ", 1)[0].strip(" ,-|")
    return title


def infer_colour(raw_name: str, rgb: list[int]) -> str:
    low = f" {raw_name.lower()} "
    for kw, canonical in COLOUR_PATTERNS:
        if re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", low):
            return canonical
    # Fallback to nearest reference colour from extracted foreground RGB
    arr = np.asarray(rgb, dtype=np.float32)
    best_col = "Grey"
    best_dist = float("inf")
    for col, ref in COLOUR_RGB_REF.items():
        d = float(np.linalg.norm(arr - np.asarray(ref, dtype=np.float32)))
        if d < best_dist:
            best_dist = d
            best_col = col
    return best_col


def infer_gender(raw_name: str, article_type: str) -> str:
    low = raw_name.lower()
    if article_type == "Makeup & Fragrance" and any(
        k in low for k in ("lipstick", "mascara", "eyeshadow", "blush", "lip gloss", "nail", "women", "for her")
    ):
        return "Women"
    if re.search(r"\bwomen'?s?\b|\bfor her\b", low):
        return "Women"
    if re.search(r"\bmen'?s?\b|\bfor him\b", low) and "women" not in low:
        return "Men"
    return "Unisex"


def extract_foreground_rgb(img: Image.Image) -> list[int]:
    small = img.convert("RGB").resize((48, 48))
    arr = np.asarray(small, dtype=np.float32)
    mask = arr.mean(axis=2) < 242
    pixels = arr[mask] if int(mask.sum()) > 30 else arr.reshape(-1, 3)
    mean = np.clip(np.round(pixels.mean(axis=0)), 0, 255).astype(int)
    return [int(mean[0]), int(mean[1]), int(mean[2])]


def fetch_and_validate_image(url: str) -> tuple[bytes, list[int], tuple[int, int]] | None:
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status != 200:
                return None
            raw = resp.read()
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) < MIN_MAX_SIDE or min(w, h) < MIN_MIN_SIDE:
                return None
            aspect = w / float(h)
            if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
                return None
            arr = np.asarray(im, dtype=np.float32)
            if float(arr.std()) < MIN_STD:
                return None

            # Preserve aspect ratio while capping max side to MAX_SIDE
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            rgb = extract_foreground_rgb(im)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
            return buf.getvalue(), rgb, im.size
    except Exception:
        return None


def brand_key(title: str) -> str:
    first = re.sub(r"[^a-z0-9]", "", title.lower().split()[0]) if title.split() else "unknown"
    return first[:12] or "unknown"


def collect_candidates(df: pd.DataFrame, spec: dict[str, Any], rng: np.random.Generator) -> list[dict[str, Any]]:
    if "name" not in df.columns or "image" not in df.columns:
        return []
    sub = df.dropna(subset=["name", "image"]).copy()
    sub["name"] = sub["name"].astype(str).str.strip()
    sub["image"] = sub["image"].astype(str).str.strip()
    sub = sub.loc[(sub["name"].str.len() >= 18) & (sub["image"].str.startswith("http"))].copy()

    # Prefer higher-rated/reviewed items when available
    if "no_of_ratings" in sub.columns:
        ratings_num = (
            sub["no_of_ratings"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.extract(r"(\d+)")[0]
            .fillna("0")
            .astype(int)
        )
        sub["pop_score"] = ratings_num
    else:
        sub["pop_score"] = 0

    pos = [k.lower() for k in spec["pos"]]
    neg = [k.lower() for k in spec["neg"]]

    def matches(name: str) -> bool:
        low = name.lower()
        if any(n in low for n in neg):
            return False
        return any(p in low for p in pos)

    mask = sub["name"].map(matches)
    sub = sub.loc[mask].copy()
    if sub.empty:
        return []

    sub["rand"] = rng.random(len(sub))
    # Mix popularity with diversity by shuffling within top half when large
    sub = sub.sort_values(by=["pop_score", "rand"], ascending=[False, True]).head(220)
    sub = sub.sort_values(by="rand").reset_index(drop=True)

    candidates: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    seen_urls: set[str] = set()
    for row in sub.to_dict(orient="records"):
        raw_name = row["name"]
        title = clean_title(raw_name)
        if len(title) < 20:
            continue
        tkey = re.sub(r"[^a-z0-9]", "", title.lower())[:28]
        if tkey in seen_titles:
            continue
        hd_url = normalize_amazon_image_url(row["image"])
        if hd_url in seen_urls or "m.media-amazon.com" not in hd_url:
            continue
        seen_titles.add(tkey)
        seen_urls.add(hd_url)
        candidates.append(
            {
                "raw_name": raw_name,
                "title": title,
                "url": hd_url,
                "brand": brand_key(title),
                "spec": spec,
            }
        )
        if len(candidates) >= spec["target"] * 4:
            break
    return candidates


def order_round_robin_multidomain(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order items round-robin across 4 domains and across distinct articleTypes per domain."""
    by_domain_art: dict[str, dict[str, list[dict[str, Any]]]] = {d: {} for d in DOMAIN_ORDER}
    for item in items:
        dom = item.get("domain", "Fashion")
        if dom not in by_domain_art:
            by_domain_art[dom] = {}
        art = item.get("articleType", "Other")
        by_domain_art[dom].setdefault(art, []).append(item)

    # First flatten each domain round-robin across its articleTypes
    domain_queues: dict[str, list[dict[str, Any]]] = {}
    for dom in DOMAIN_ORDER:
        art_map = by_domain_art.get(dom, {})
        art_keys = sorted(art_map.keys())
        queue: list[dict[str, Any]] = []
        depth = 0
        while True:
            added = False
            for ak in art_keys:
                bucket = art_map[ak]
                if depth < len(bucket):
                    queue.append(bucket[depth])
                    added = True
            if not added:
                break
            depth += 1
        domain_queues[dom] = queue

    # Now interleave across the 4 domains round-robin
    ordered: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for dom in DOMAIN_ORDER:
            q = domain_queues.get(dom, [])
            if idx < len(q):
                ordered.append(q[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def main() -> None:
    if not CATALOG_JSON.exists():
        raise FileNotFoundError(f"Existing catalog not found at {CATALOG_JSON}")

    raw_existing: list[dict[str, Any]] = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    fashion_items: list[dict[str, Any]] = []
    for item in raw_existing:
        item_id = str(item.get("id", ""))
        if item_id.startswith("amz_") or item.get("source") == "kaggle-amazon":
            continue
        tagged = dict(item)
        tagged["id"] = item_id
        tagged["domain"] = "Fashion"
        tagged["source"] = "kaggle-fashion"
        fashion_items.append(tagged)

    # Clean out any previous amz_*.jpg for idempotency
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    removed_old = 0
    for old_img in IMAGES_DIR.glob("amz_*.jpg"):
        old_img.unlink()
        removed_old += 1
    print(f"Preserved {len(fashion_items)} Fashion HD items (removed {removed_old} previous amz_*.jpg)")

    api = kaggle.KaggleApi()
    api.authenticate()

    rng = np.random.default_rng(SEED)
    used_hashes: set[str] = set()
    used_titles_global: set[str] = set()
    new_items: list[dict[str, Any]] = []
    dims_log: list[tuple[int, int]] = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        needed_files = sorted({f for spec in CATEGORY_SPECS for f in spec["files"]})
        loaded_dfs: dict[str, pd.DataFrame] = {}
        for fname in needed_files:
            csv_path = download_csv(api, fname, td_path)
            loaded_dfs[fname] = pd.read_csv(csv_path, on_bad_lines="skip")
            print(f"Loaded {fname}: {len(loaded_dfs[fname])} rows")

        for spec in CATEGORY_SPECS:
            frames = [loaded_dfs[f] for f in spec["files"] if f in loaded_dfs]
            combined_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            candidates = collect_candidates(combined_df, spec, rng)
            target = int(spec["target"])
            brand_counts: dict[str, int] = {}
            chosen_for_cat: list[dict[str, Any]] = []

            # Fetch in parallel batches to avoid wasting requests
            with ThreadPoolExecutor(max_workers=8) as pool:
                batch_start = 0
                batch_size = min(len(candidates), target * 2)
                while len(chosen_for_cat) < target and batch_start < len(candidates):
                    batch = candidates[batch_start : batch_start + batch_size]
                    batch_start += batch_size
                    futures = {pool.submit(fetch_and_validate_image, c["url"]): c for c in batch}
                    for fut in as_completed(futures):
                        if len(chosen_for_cat) >= target:
                            continue
                        cand = futures[fut]
                        if brand_counts.get(cand["brand"], 0) >= 2:
                            continue
                        tkey = re.sub(r"[^a-z0-9]", "", cand["title"].lower())[:28]
                        if tkey in used_titles_global:
                            continue
                        res = fut.result()
                        if res is None:
                            continue
                        jpg_bytes, rgb, (w, h) = res
                        digest = hashlib.sha1(cand["url"].encode("utf-8")).hexdigest()[:8]
                        if digest in used_hashes:
                            continue
                        item_id = f"amz_{digest}"
                        out_path = IMAGES_DIR / f"{item_id}.jpg"
                        out_path.write_bytes(jpg_bytes)

                        colour = infer_colour(cand["raw_name"], rgb)
                        gender = infer_gender(cand["raw_name"], spec["articleType"])
                        entry = {
                            "id": item_id,
                            "title": cand["title"],
                            "domain": spec["domain"],
                            "source": "kaggle-amazon",
                            "gender": gender,
                            "masterCategory": spec["masterCategory"],
                            "subCategory": spec["subCategory"],
                            "articleType": spec["articleType"],
                            "baseColour": colour,
                            "usage": spec["usage"],
                            "season": "All Season",
                            "image_url": f"./catalog/images/{item_id}.jpg",
                            "rgb": rgb,
                        }
                        used_hashes.add(digest)
                        used_titles_global.add(tkey)
                        brand_counts[cand["brand"]] = brand_counts.get(cand["brand"], 0) + 1
                        chosen_for_cat.append(entry)
                        dims_log.append((w, h))

            print(f"  [{spec['domain']}] {spec['articleType']}: {len(chosen_for_cat)}/{target} HD items added")
            new_items.extend(chosen_for_cat)

    merged = order_round_robin_multidomain(fashion_items + new_items)
    CATALOG_JSON.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary verification
    total_bytes = sum(p.stat().st_size for p in IMAGES_DIR.glob("*.jpg"))
    domain_counts: dict[str, int] = {}
    art_counts: dict[str, int] = {}
    for item in merged:
        d = item["domain"]
        a = item["articleType"]
        domain_counts[d] = domain_counts.get(d, 0) + 1
        art_counts[a] = art_counts.get(a, 0) + 1

    print("\n=== MULTI-DOMAIN CATALOG SUMMARY ===")
    print(f"Total SKUs: {len(merged)}")
    print(f"Total image folder size: {total_bytes / (1024 * 1024):.2f} MB")
    print("Domains:", domain_counts)
    print("First 4 domains:", [i["domain"] for i in merged[:4]])
    print("First 12 articleTypes:", [i["articleType"] for i in merged[:12]])
    if dims_log:
        ws = [d[0] for d in dims_log]
        hs = [d[1] for d in dims_log]
        print(f"New Amazon HD dims: width {min(ws)}..{max(ws)}, height {min(hs)}..{max(hs)}")
    print("ArticleType counts:", dict(sorted(art_counts.items())))


if __name__ == "__main__":
    main()
