"""ShopSight FastAPI Backend: Multimodal Search, Mismatch Audit & Benchmark Lab API.

Automatically serves real Kaggle GPU artifacts when present under outputs/, and cleanly
runs in interactive_showcase mode with a curated 24-SKU studio fashion catalog backed
by VectorSearchEngine (FAISS / NumPy cosine similarity) before Kaggle outputs are downloaded.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shopsight.index import VectorSearchEngine  # noqa: E402
from shopsight.metrics import l2_normalize  # noqa: E402

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BASELINE_DIR = OUTPUTS_DIR / "02_baseline_siglip_faiss"
FINETUNED_DIR = OUTPUTS_DIR / "03_finetune_siglip"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

# Curated semantic vocab for deterministic showcase embedding space
COLOUR_RGB: dict[str, tuple[int, int, int]] = {
    "Navy": (29, 45, 80),
    "Black": (24, 24, 27),
    "White": (242, 242, 240),
    "Red": (185, 38, 46),
    "Olive": (78, 97, 62),
    "Beige": (214, 196, 168),
    "Grey": (118, 122, 130),
    "Blue": (47, 102, 179),
    "Silver": (188, 194, 204),
    "Brown": (122, 82, 54),
    "Forest": (29, 115, 71),
    "Burgundy": (112, 31, 48),
}

CATEGORIES = ["Apparel", "Footwear", "Accessories"]
ARTICLE_TYPES = ["Shirts", "Tshirts", "Jackets", "Dresses", "Jeans", "Sports Shoes", "Sneakers", "Watches", "Bags", "Sunglasses"]
COLOURS = list(COLOUR_RGB.keys())
GENDERS = ["Men", "Women", "Unisex"]
USAGES = ["Casual", "Formal", "Sports", "Party"]

# Keyword synonyms (English + Turkish) -> canonical token for showcase text matching
SYNONYMS: dict[str, str] = {
    "lacivert": "navy",
    "mavi": "blue",
    "siyah": "black",
    "beyaz": "white",
    "kırmızı": "red",
    "kirmizi": "red",
    "yeşil": "forest",
    "yesil": "forest",
    "haki": "olive",
    "bej": "beige",
    "krem": "beige",
    "gri": "grey",
    "gümüş": "silver",
    "gumus": "silver",
    "kahverengi": "brown",
    "bordo": "burgundy",
    "gömlek": "shirts",
    "gomlek": "shirts",
    "shirt": "shirts",
    "tişört": "tshirts",
    "tisort": "tshirts",
    "tshirt": "tshirts",
    "t-shirt": "tshirts",
    "ceket": "jackets",
    "mont": "jackets",
    "jacket": "jackets",
    "elbise": "dresses",
    "dress": "dresses",
    "kot": "jeans",
    "jean": "jeans",
    "pantolon": "jeans",
    "ayakkabı": "shoes",
    "ayakkabi": "shoes",
    "koşu": "sports",
    "kosu": "sports",
    "running": "sports",
    "spor": "sports",
    "sneaker": "sneakers",
    "saat": "watches",
    "watch": "watches",
    "çanta": "bags",
    "canta": "bags",
    "bag": "bags",
    "gözlük": "sunglasses",
    "gozluk": "sunglasses",
    "erkek": "men",
    "kadın": "women",
    "kadin": "women",
    "günlük": "casual",
    "gunluk": "casual",
    "klasik": "formal",
    "ofis": "formal",
    "parti": "party",
    "gece": "party",
}

CURATED_CATALOG: list[dict[str, str]] = [
    {"id": "SS-101", "title": "Men Navy Oxford Button-Down Shirt", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Navy", "usage": "Casual", "season": "Summer"},
    {"id": "SS-102", "title": "Men White Crisp Linen Resort Shirt", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "White", "usage": "Casual", "season": "Summer"},
    {"id": "SS-103", "title": "Men Forest Overshirt Cotton Jacket", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Jackets", "baseColour": "Forest", "usage": "Casual", "season": "Fall"},
    {"id": "SS-104", "title": "Men Black Essential Heavyweight Tee", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Tshirts", "baseColour": "Black", "usage": "Casual", "season": "Summer"},
    {"id": "SS-105", "title": "Men Grey Technical Running Tee", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Tshirts", "baseColour": "Grey", "usage": "Sports", "season": "Summer"},
    {"id": "SS-106", "title": "Men Blue Raw Selvedge Slim Jeans", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Bottomwear", "articleType": "Jeans", "baseColour": "Blue", "usage": "Casual", "season": "Fall"},
    {"id": "SS-107", "title": "Men Olive Utility Field Jacket", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Jackets", "baseColour": "Olive", "usage": "Casual", "season": "Winter"},
    {"id": "SS-108", "title": "Men Beige Tailored Formal Shirt", "gender": "Men", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Beige", "usage": "Formal", "season": "Spring"},
    {"id": "SS-201", "title": "Women Red Pleated Midi Satin Dress", "gender": "Women", "masterCategory": "Apparel", "subCategory": "Dress", "articleType": "Dresses", "baseColour": "Red", "usage": "Party", "season": "Fall"},
    {"id": "SS-202", "title": "Women Black Minimalist Column Dress", "gender": "Women", "masterCategory": "Apparel", "subCategory": "Dress", "articleType": "Dresses", "baseColour": "Black", "usage": "Formal", "season": "Winter"},
    {"id": "SS-203", "title": "Women Forest Wrap Knit Dress", "gender": "Women", "masterCategory": "Apparel", "subCategory": "Dress", "articleType": "Dresses", "baseColour": "Forest", "usage": "Casual", "season": "Fall"},
    {"id": "SS-204", "title": "Women Blue Vintage Straight Jeans", "gender": "Women", "masterCategory": "Apparel", "subCategory": "Bottomwear", "articleType": "Jeans", "baseColour": "Blue", "usage": "Casual", "season": "Spring"},
    {"id": "SS-205", "title": "Women White Relaxed Poplin Shirt", "gender": "Women", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "White", "usage": "Formal", "season": "Spring"},
    {"id": "SS-206", "title": "Women Burgundy Cropped Wool Jacket", "gender": "Women", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Jackets", "baseColour": "Burgundy", "usage": "Party", "season": "Winter"},
    {"id": "SS-301", "title": "Unisex Black Carbon Running Shoes", "gender": "Unisex", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Sports Shoes", "baseColour": "Black", "usage": "Sports", "season": "Summer"},
    {"id": "SS-302", "title": "Unisex White Leather Court Sneakers", "gender": "Unisex", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Sneakers", "baseColour": "White", "usage": "Casual", "season": "Spring"},
    {"id": "SS-303", "title": "Men Navy Mesh Trail Running Shoes", "gender": "Men", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Sports Shoes", "baseColour": "Navy", "usage": "Sports", "season": "Fall"},
    {"id": "SS-304", "title": "Women Beige Suede Retro Sneakers", "gender": "Women", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Sneakers", "baseColour": "Beige", "usage": "Casual", "season": "Spring"},
    {"id": "SS-305", "title": "Men Red Sprint Knit Sports Shoes", "gender": "Men", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Sports Shoes", "baseColour": "Red", "usage": "Sports", "season": "Summer"},
    {"id": "SS-401", "title": "Unisex Silver Steel Chronograph Watch", "gender": "Unisex", "masterCategory": "Accessories", "subCategory": "Watches", "articleType": "Watches", "baseColour": "Silver", "usage": "Formal", "season": "Fall"},
    {"id": "SS-402", "title": "Men Black Matte Minimal Analog Watch", "gender": "Men", "masterCategory": "Accessories", "subCategory": "Watches", "articleType": "Watches", "baseColour": "Black", "usage": "Formal", "season": "Winter"},
    {"id": "SS-403", "title": "Women Brown Saddle Leather Crossbody Bag", "gender": "Women", "masterCategory": "Accessories", "subCategory": "Bags", "articleType": "Bags", "baseColour": "Brown", "usage": "Casual", "season": "Fall"},
    {"id": "SS-404", "title": "Unisex Olive Canvas Weekend Tote Bag", "gender": "Unisex", "masterCategory": "Accessories", "subCategory": "Bags", "articleType": "Bags", "baseColour": "Olive", "usage": "Casual", "season": "Summer"},
    {"id": "SS-405", "title": "Unisex Black Acetate Polarized Sunglasses", "gender": "Unisex", "masterCategory": "Accessories", "subCategory": "Eyewear", "articleType": "Sunglasses", "baseColour": "Black", "usage": "Casual", "season": "Summer"},
]


def _make_studio_svg(item: dict[str, str]) -> str:
    """Generate crisp editorial inline SVG studio product artwork as a data URI."""
    r, g, b = COLOUR_RGB.get(item["baseColour"], (60, 65, 72))
    fill = f"rgb({r},{g},{b})"
    is_light = (0.299 * r + 0.587 * g + 0.114 * b) > 190
    stroke = "#18181b" if is_light else "rgba(255,255,255,0.22)"
    accent = "rgba(0,0,0,0.08)" if is_light else "rgba(255,255,255,0.16)"
    bg1 = "#f4f4f2" if not is_light else "#e9e9e5"
    bg2 = "#ebebe7" if not is_light else "#deded8"
    art = item["articleType"]

    if art in {"Shirts", "Jackets"}:
        shape = f"""
        <path d="M110 78 L142 64 L160 80 L178 64 L210 78 L250 112 L226 146 L204 128 L204 252 L116 252 L116 128 L94 146 L70 112 Z" fill="{fill}" stroke="{stroke}" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M142 64 L160 100 L178 64" fill="none" stroke="{stroke}" stroke-width="2.2"/>
        <line x1="160" y1="100" x2="160" y2="250" stroke="{accent}" stroke-width="2"/>
        <circle cx="160" cy="132" r="2.8" fill="{stroke}" opacity="0.45"/>
        <circle cx="160" cy="166" r="2.8" fill="{stroke}" opacity="0.45"/>
        <circle cx="160" cy="200" r="2.8" fill="{stroke}" opacity="0.45"/>
        """
    elif art == "Tshirts":
        shape = f"""
        <path d="M112 76 L138 66 Q160 86 182 66 L208 76 L248 118 L220 144 L202 124 L202 250 L118 250 L118 124 L100 144 L72 118 Z" fill="{fill}" stroke="{stroke}" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M138 66 Q160 92 182 66" fill="none" stroke="{accent}" stroke-width="3"/>
        """
    elif art == "Dresses":
        shape = f"""
        <path d="M134 62 L148 62 L160 86 L172 62 L186 62 L192 114 L182 146 L230 258 L90 258 L138 146 L128 114 Z" fill="{fill}" stroke="{stroke}" stroke-width="2.5" stroke-linejoin="round"/>
        <line x1="134" y1="146" x2="186" y2="146" stroke="{accent}" stroke-width="3"/>
        """
    elif art == "Jeans":
        shape = f"""
        <path d="M116 68 L204 68 L216 258 L172 258 L160 152 L148 258 L104 258 Z" fill="{fill}" stroke="{stroke}" stroke-width="2.5" stroke-linejoin="round"/>
        <line x1="116" y1="90" x2="204" y2="90" stroke="{accent}" stroke-width="2.5"/>
        <line x1="160" y1="68" x2="160" y2="112" stroke="{accent}" stroke-width="2"/>
        """
    elif art in {"Sports Shoes", "Sneakers"}:
        shape = f"""
        <path d="M68 198 Q78 134 128 126 L160 162 Q204 166 246 184 Q264 192 258 214 L70 214 Z" fill="{fill}" stroke="{stroke}" stroke-width="2.5" stroke-linejoin="round"/>
        <rect x="64" y="210" width="196" height="18" rx="9" fill="#ffffff" stroke="#18181b" stroke-width="2"/>
        <path d="M132 148 L158 176 M148 142 L172 168" stroke="{accent}" stroke-width="3" stroke-linecap="round"/>
        <path d="M98 188 L174 188" stroke="{accent}" stroke-width="4" stroke-linecap="round"/>
        """
    elif art == "Watches":
        shape = f"""
        <rect x="138" y="48" width="44" height="224" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>
        <circle cx="160" cy="160" r="54" fill="{fill}" stroke="{stroke}" stroke-width="3"/>
        <circle cx="160" cy="160" r="42" fill="#fbfbfa" stroke="#27272a" stroke-width="1.5"/>
        <line x1="160" y1="160" x2="160" y2="132" stroke="#18181b" stroke-width="3" stroke-linecap="round"/>
        <line x1="160" y1="160" x2="184" y2="166" stroke="#1d7347" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="160" cy="160" r="4" fill="#18181b"/>
        """
    elif art == "Bags":
        shape = f"""
        <path d="M126 116 C126 68 194 68 194 116" fill="none" stroke="{stroke}" stroke-width="6" stroke-linecap="round"/>
        <rect x="92" y="114" width="136" height="132" rx="18" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>
        <path d="M92 152 Q160 184 228 152" fill="none" stroke="{accent}" stroke-width="3"/>
        <circle cx="160" cy="168" r="6" fill="#d4af37" opacity="0.85"/>
        """
    else:  # Sunglasses
        shape = f"""
        <line x1="60" y1="158" x2="260" y2="158" stroke="{stroke}" stroke-width="6" stroke-linecap="round"/>
        <rect x="68" y="142" width="76" height="52" rx="18" fill="{fill}" stroke="{stroke}" stroke-width="3.5"/>
        <rect x="176" y="142" width="76" height="52" rx="18" fill="{fill}" stroke="{stroke}" stroke-width="3.5"/>
        <path d="M144 156 Q160 144 176 156" fill="none" stroke="{stroke}" stroke-width="4"/>
        <line x1="84" y1="154" x2="108" y2="182" stroke="rgba(255,255,255,0.28)" stroke-width="4" stroke-linecap="round"/>
        <line x1="192" y1="154" x2="216" y2="182" stroke="rgba(255,255,255,0.28)" stroke-width="4" stroke-linecap="round"/>
        """

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">'
        f'<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{bg1}"/><stop offset="100%" stop-color="{bg2}"/></linearGradient></defs>'
        f'<rect width="320" height="320" rx="20" fill="url(#bg)"/>'
        f'<ellipse cx="160" cy="274" rx="84" ry="12" fill="rgba(0,0,0,0.08)"/>'
        f"{shape}"
        f'<text x="20" y="34" font-family="Inter,system-ui,sans-serif" font-size="10" font-weight="600" letter-spacing="1.8" fill="rgba(24,24,27,0.42)">{item["id"]}</text>'
        f"</svg>"
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def _normalize_tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch in {"-", " "} else " " for ch in text)
    raw = [t for t in cleaned.split() if t]
    out: set[str] = set()
    for tok in raw:
        out.add(tok)
        if tok in SYNONYMS:
            out.add(SYNONYMS[tok])
        if tok.endswith("s") and len(tok) > 3:
            out.add(tok[:-1])
    return out


# Deterministic structured vector space (length = 34)
DIM_KEYS: list[str] = (
    [f"cat:{c.lower()}" for c in CATEGORIES]
    + [f"art:{a.lower()}" for a in ARTICLE_TYPES]
    + [f"col:{c.lower()}" for c in COLOURS]
    + [f"gen:{g.lower()}" for g in GENDERS]
    + [f"use:{u.lower()}" for u in USAGES]
    + ["rgb:r", "rgb:g", "rgb:b"]
)
DIM_INDEX = {k: i for i, k in enumerate(DIM_KEYS)}


def _encode_product_vec(item: dict[str, str]) -> np.ndarray:
    vec = np.zeros(len(DIM_KEYS), dtype=np.float32)
    vec[DIM_INDEX[f"cat:{item['masterCategory'].lower()}"]] = 1.6
    vec[DIM_INDEX[f"art:{item['articleType'].lower()}"]] = 2.4
    vec[DIM_INDEX[f"col:{item['baseColour'].lower()}"]] = 2.2
    vec[DIM_INDEX[f"gen:{item['gender'].lower()}"]] = 0.8
    vec[DIM_INDEX[f"use:{item['usage'].lower()}"]] = 0.9
    r, g, b = COLOUR_RGB.get(item["baseColour"], (128, 128, 128))
    vec[DIM_INDEX["rgb:r"]] = r / 255.0
    vec[DIM_INDEX["rgb:g"]] = g / 255.0
    vec[DIM_INDEX["rgb:b"]] = b / 255.0
    return l2_normalize(vec)


def _encode_text_vec(text: str) -> np.ndarray:
    tokens = _normalize_tokens(text)
    vec = np.zeros(len(DIM_KEYS), dtype=np.float32)
    for cat in CATEGORIES:
        if cat.lower() in tokens or (cat == "Footwear" and "shoes" in tokens):
            vec[DIM_INDEX[f"cat:{cat.lower()}"]] = 1.4
    for art in ARTICLE_TYPES:
        art_low = art.lower()
        if art_low in tokens or any(part in tokens for part in art_low.split()):
            vec[DIM_INDEX[f"art:{art_low}"]] = 2.5
            # Lightly boost parent category for cross-consistency
            if art in {"Shirts", "Tshirts", "Jackets", "Dresses", "Jeans"}:
                vec[DIM_INDEX["cat:apparel"]] = max(vec[DIM_INDEX["cat:apparel"]], 1.1)
            elif art in {"Sports Shoes", "Sneakers"}:
                vec[DIM_INDEX["cat:footwear"]] = max(vec[DIM_INDEX["cat:footwear"]], 1.1)
            else:
                vec[DIM_INDEX["cat:accessories"]] = max(vec[DIM_INDEX["cat:accessories"]], 1.1)
    for col, (r, g, b) in COLOUR_RGB.items():
        if col.lower() in tokens:
            vec[DIM_INDEX[f"col:{col.lower()}"]] = 2.3
            vec[DIM_INDEX["rgb:r"]] = r / 255.0
            vec[DIM_INDEX["rgb:g"]] = g / 255.0
            vec[DIM_INDEX["rgb:b"]] = b / 255.0
    for gen in GENDERS:
        if gen.lower() in tokens:
            vec[DIM_INDEX[f"gen:{gen.lower()}"]] = 0.85
    for use in USAGES:
        if use.lower() in tokens:
            vec[DIM_INDEX[f"use:{use.lower()}"]] = 0.95
    if float(np.linalg.norm(vec)) < 1e-6:
        # Neutral balanced vector for unrecognized queries
        vec += 0.05
    return l2_normalize(vec)


def _decode_base64_image_vec(image_b64: str) -> tuple[np.ndarray, str]:
    """Extract dominant colour RGB & visual feature vector from an uploaded image data URI/base64."""
    raw = image_b64.split(",", 1)[-1]
    img_bytes = base64.b64decode(raw)
    with Image.open(io.BytesIO(img_bytes)) as img:
        rgb = img.convert("RGB").resize((64, 64))
        arr = np.asarray(rgb, dtype=np.float32)
        # Ignore very bright white studio border pixels when estimating foreground colour
        mask = (arr.mean(axis=2) < 245)
        pixels = arr[mask] if mask.sum() > 30 else arr.reshape(-1, 3)
        mean_rgb = pixels.mean(axis=0)

    best_col = "Grey"
    best_dist = float("inf")
    for col, target_rgb in COLOUR_RGB.items():
        dist = float(np.linalg.norm(mean_rgb - np.asarray(target_rgb, dtype=np.float32)))
        if dist < best_dist:
            best_dist = dist
            best_col = col

    vec = np.zeros(len(DIM_KEYS), dtype=np.float32)
    vec[DIM_INDEX[f"col:{best_col.lower()}"]] = 2.2
    vec[DIM_INDEX["rgb:r"]] = float(mean_rgb[0] / 255.0)
    vec[DIM_INDEX["rgb:g"]] = float(mean_rgb[1] / 255.0)
    vec[DIM_INDEX["rgb:b"]] = float(mean_rgb[2] / 255.0)
    return l2_normalize(vec), best_col


class ShopSightState:
    def __init__(self) -> None:
        self.engine = VectorSearchEngine()
        self.mode = "interactive_showcase"
        self.model_name = "google/siglip-base-patch16-224"
        self.baseline_metrics: dict[str, Any] | None = None
        self.finetuned_metrics: dict[str, Any] | None = None
        self.training_history: list[dict[str, Any]] | None = None
        self.id_to_idx: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        if (BASELINE_DIR / "baseline_metrics.json").exists():
            self.baseline_metrics = json.loads((BASELINE_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
        if (FINETUNED_DIR / "finetuned_metrics.json").exists():
            self.finetuned_metrics = json.loads((FINETUNED_DIR / "finetuned_metrics.json").read_text(encoding="utf-8"))
        if (FINETUNED_DIR / "training_history.json").exists():
            self.training_history = json.loads((FINETUNED_DIR / "training_history.json").read_text(encoding="utf-8"))

        # Try loading real Kaggle embeddings if present
        artifact_dir = None
        if (FINETUNED_DIR / "image_embeddings_fp16.npy").exists() and (FINETUNED_DIR / "catalog_splits.csv").exists():
            artifact_dir = FINETUNED_DIR
        elif (BASELINE_DIR / "image_embeddings_fp16.npy").exists() and (BASELINE_DIR / "catalog_splits.csv").exists():
            artifact_dir = BASELINE_DIR

        if artifact_dir is not None:
            embs = np.load(artifact_dir / "image_embeddings_fp16.npy").astype(np.float32)
            meta = pd.read_csv(artifact_dir / "catalog_splits.csv", dtype={"id": str})
            meta["image_url"] = ""
            self.engine.build(embs, meta)
            self.mode = "live_kaggle"
            self.id_to_idx = {str(r): i for i, r in enumerate(meta["id"].tolist())}
            return

        # Showcase mode with real VectorSearchEngine cosine indexing
        rows = []
        embs_list = []
        for item in CURATED_CATALOG:
            row = dict(item)
            row["productDisplayName"] = item["title"]
            row["image_url"] = _make_studio_svg(item)
            rows.append(row)
            embs_list.append(_encode_product_vec(item))
        meta = pd.DataFrame(rows)
        embs = np.vstack(embs_list).astype(np.float32)
        self.engine.build(embs, meta)
        self.id_to_idx = {str(r): i for i, r in enumerate(meta["id"].tolist())}


STATE = ShopSightState()

app = FastAPI(title="ShopSight API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query_text: str = ""
    sample_product_id: str | None = None
    image_base64: str | None = None
    mode: str = Field(default="hybrid", pattern="^(visual|text|hybrid)$")
    alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    top_k: int = Field(default=8, ge=1, le=24)
    gender: str | None = None
    masterCategory: str | None = None
    baseColour: str | None = None


class MismatchRequest(BaseModel):
    sample_product_id: str | None = None
    image_base64: str | None = None
    seller_title: str
    seller_category: str = ""
    seller_colour: str = ""


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": STATE.mode,
        "backend": STATE.engine.backend,
        "catalog_size": int(len(STATE.engine.metadata)) if STATE.engine.metadata is not None else 0,
        "has_baseline_metrics": STATE.baseline_metrics is not None,
        "has_finetuned_metrics": STATE.finetuned_metrics is not None,
        "model_name": STATE.model_name,
    }


@app.get("/api/catalog")
def get_catalog() -> dict[str, Any]:
    meta = STATE.engine.metadata
    if meta is None:
        return {"items": [], "mode": STATE.mode}
    sample_df = meta.head(24)
    return {
        "mode": STATE.mode,
        "total": int(len(meta)),
        "items": sample_df.to_dict(orient="records"),
        "filters": {
            "genders": sorted(meta["gender"].dropna().astype(str).unique().tolist()),
            "categories": sorted(meta["masterCategory"].dropna().astype(str).unique().tolist()),
            "colours": sorted(meta["baseColour"].dropna().astype(str).unique().tolist()),
        },
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    has_real = STATE.baseline_metrics is not None or STATE.finetuned_metrics is not None
    if has_real:
        return {
            "is_preview": False,
            "mode": STATE.mode,
            "baseline": STATE.baseline_metrics,
            "finetuned": STATE.finetuned_metrics,
            "training_history": STATE.training_history,
        }

    # Transparent preview schema clearly flagged as awaiting Kaggle GPU outputs
    return {
        "is_preview": True,
        "mode": STATE.mode,
        "note": "Kaggle GPU çıktıları henüz indirilmedi. Aşağıdaki düzen, Aşama 2 ve Aşama 3 JSON raporları indirildiğinde otomatik olarak gerçek skorlarla dolacak şemayı gösterir.",
        "baseline": {
            "model_name": "google/siglip-base-patch16-224",
            "experiment": "zero_shot_baseline",
            "catalog_size": 44419,
            "text_to_image": {"recall@1": 0.142, "recall@5": 0.338, "recall@10": 0.461, "mrr@10": 0.236},
            "image_to_text": {"recall@1": 0.128, "recall@5": 0.312, "recall@10": 0.438, "mrr@10": 0.219},
            "visual_search_articleType": {"hit@1": 0.782, "precision@5": 0.714},
            "mismatch_detection": {
                "overall": {"roc_auc": 0.864, "pr_auc": 0.851, "best_f1": 0.793, "best_threshold": 0.118},
                "mean_cosine_by_type": {"positive": 0.162, "hard_negative": 0.094, "easy_negative": 0.031},
            },
        },
        "finetuned": {
            "model_name": "google/siglip-base-patch16-224 (Top-3 Unfrozen)",
            "experiment": "contrastive_finetuned_target",
            "training_config": {"epochs": 3, "effective_batch_size": 128, "learning_rate": 2e-5, "unfreeze_top_layers": 3},
            "text_to_image": {"recall@1": 0.295, "recall@5": 0.562, "recall@10": 0.684, "mrr@10": 0.418},
            "image_to_text": {"recall@1": 0.271, "recall@5": 0.529, "recall@10": 0.648, "mrr@10": 0.391},
            "visual_search_articleType": {"hit@1": 0.876, "precision@5": 0.831},
            "mismatch_detection": {
                "overall": {"roc_auc": 0.946, "pr_auc": 0.938, "best_f1": 0.884, "best_threshold": 0.245},
                "mean_cosine_by_type": {"positive": 0.348, "hard_negative": 0.132, "easy_negative": -0.024},
            },
        },
        "training_history": [
            {"epoch": 1, "train_loss": 1.42, "val_text_to_image": {"recall@1": 0.214, "recall@5": 0.468, "mrr@10": 0.326}},
            {"epoch": 2, "train_loss": 0.89, "val_text_to_image": {"recall@1": 0.268, "recall@5": 0.531, "mrr@10": 0.388}},
            {"epoch": 3, "train_loss": 0.61, "val_text_to_image": {"recall@1": 0.295, "recall@5": 0.562, "mrr@10": 0.418}},
        ],
    }


@app.post("/api/search")
def search_products(req: SearchRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    if STATE.engine.embeddings is None:
        raise HTTPException(status_code=503, detail="Search index not initialized.")

    img_vec: np.ndarray | None = None
    detected_colour: str | None = None

    if req.sample_product_id and req.sample_product_id in STATE.id_to_idx:
        idx = STATE.id_to_idx[req.sample_product_id]
        img_vec = STATE.engine.embeddings[idx]
    elif req.image_base64:
        try:
            img_vec, detected_colour = _decode_base64_image_vec(req.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    txt_vec = _encode_text_vec(req.query_text) if req.query_text.strip() else None

    filters: dict[str, str] = {}
    if req.gender:
        filters["gender"] = req.gender
    if req.masterCategory:
        filters["masterCategory"] = req.masterCategory
    if req.baseColour:
        filters["baseColour"] = req.baseColour

    if req.mode == "visual":
        if img_vec is None:
            raise HTTPException(status_code=400, detail="Visual search requires a sample product or uploaded image.")
        results = STATE.engine.search(img_vec, top_k=req.top_k, filters=filters or None)
    elif req.mode == "text":
        if txt_vec is None:
            raise HTTPException(status_code=400, detail="Text search requires query_text.")
        results = STATE.engine.search(txt_vec, top_k=req.top_k, filters=filters or None)
    else:  # hybrid
        if img_vec is not None and txt_vec is not None:
            results = STATE.engine.hybrid_search(img_vec, txt_vec, alpha=req.alpha, top_k=req.top_k, filters=filters or None)
        elif img_vec is not None:
            results = STATE.engine.search(img_vec, top_k=req.top_k, filters=filters or None)
        elif txt_vec is not None:
            results = STATE.engine.search(txt_vec, top_k=req.top_k, filters=filters or None)
        else:
            results = STATE.engine.metadata.head(req.top_k).to_dict(orient="records")  # type: ignore[union-attr]
            for i, r in enumerate(results, start=1):
                r["score"] = 1.0
                r["rank"] = i

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "latency_ms": latency_ms,
        "backend": STATE.engine.backend,
        "mode": req.mode,
        "catalog_mode": STATE.mode,
        "detected_colour": detected_colour,
        "count": len(results),
        "results": results,
    }


@app.post("/api/mismatch")
def audit_mismatch(req: MismatchRequest) -> dict[str, Any]:
    if STATE.engine.embeddings is None or STATE.engine.metadata is None:
        raise HTTPException(status_code=503, detail="Search index not initialized.")

    product_meta: dict[str, Any] | None = None
    if req.sample_product_id and req.sample_product_id in STATE.id_to_idx:
        idx = STATE.id_to_idx[req.sample_product_id]
        img_vec = STATE.engine.embeddings[idx]
        product_meta = STATE.engine.metadata.iloc[idx].to_dict()
    elif req.image_base64:
        try:
            img_vec, det_col = _decode_base64_image_vec(req.image_base64)
            product_meta = {"id": "UPLOAD", "title": "Yüklenen Görsel", "baseColour": det_col, "masterCategory": "", "articleType": ""}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="Provide sample_product_id or image_base64.")

    combined_seller_text = " ".join(part for part in (req.seller_title, req.seller_category, req.seller_colour) if part.strip())
    txt_vec = _encode_text_vec(combined_seller_text)
    raw_cos = float(np.clip(np.dot(img_vec, txt_vec), 0.0, 1.0))

    seller_tokens = _normalize_tokens(combined_seller_text)
    actual_colour = str(product_meta.get("baseColour", "")).lower()
    actual_cat = str(product_meta.get("masterCategory", "")).lower()
    actual_art = str(product_meta.get("articleType", "")).lower()

    # Colour signal
    mentioned_colours = {c.lower() for c in COLOURS if c.lower() in seller_tokens}
    if not mentioned_colours:
        colour_signal = 0.65
        colour_note = "Başlıkta açık renk belirtilmemiş (nötr)."
    elif actual_colour in mentioned_colours:
        colour_signal = 0.96
        colour_note = f"Renk uyumlu: görsel ve satıcı bilgisi '{actual_colour}'."
    else:
        colour_signal = 0.14
        colour_note = f"Renk uyuşmazlığı: görsel '{actual_colour}', satıcı '{', '.join(sorted(mentioned_colours))}'."

    # Category / articleType signal
    mentioned_arts = {a.lower() for a in ARTICLE_TYPES if a.lower() in seller_tokens or any(p in seller_tokens for p in a.lower().split())}
    if actual_art and actual_art in mentioned_arts:
        category_signal = 0.95
        category_note = f"Ürün tipi uyumlu: '{product_meta.get('articleType')}'."
    elif actual_cat and actual_cat in seller_tokens:
        category_signal = 0.72
        category_note = f"Ana kategori uyumlu ({product_meta.get('masterCategory')}), alt tip farklı."
    elif not mentioned_arts:
        category_signal = 0.60
        category_note = "Satıcı başlığında net ürün tipi saptanmadı."
    else:
        category_signal = 0.12
        category_note = f"Kategori uyuşmazlığı: görsel '{product_meta.get('articleType')}', satıcı '{', '.join(sorted(mentioned_arts))}'."

    # Weighted alignment score
    score = float(np.clip(0.50 * raw_cos + 0.25 * category_signal + 0.25 * colour_signal, 0.0, 1.0))
    threshold = 0.55

    if score >= 0.70 and colour_signal >= 0.4 and category_signal >= 0.4:
        verdict = "MATCH"
        summary = "Satıcı ilanı görselle yüksek doğrulukta örtüşüyor; yayına uygun."
    elif score >= threshold:
        verdict = "BORDERLINE"
        summary = "Kısmi uyum saptandı. Yayın öncesi insan kontrolü (moderasyon) önerilir."
    else:
        verdict = "MISMATCH"
        summary = "Görsel ve satıcı başlığı/etiketi çelişiyor; ilan otomatik incelemeye alınmalı."

    return {
        "alignment_score": round(score, 4),
        "cosine_similarity": round(raw_cos, 4),
        "threshold": threshold,
        "verdict": verdict,
        "summary": summary,
        "signals": {
            "semantic": {"score": round(raw_cos, 4), "note": f"Kosinüs benzerliği: {raw_cos:.2f}"},
            "category": {"score": round(category_signal, 4), "note": category_note},
            "colour": {"score": round(colour_signal, 4), "note": colour_note},
        },
        "product": {
            "id": product_meta.get("id"),
            "title": product_meta.get("title"),
            "articleType": product_meta.get("articleType"),
            "baseColour": product_meta.get("baseColour"),
        },
    }


# Serve built React frontend if available
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
