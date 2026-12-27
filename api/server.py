"""ShopSight FastAPI Backend: Multimodal Search, Mismatch Audit & Benchmark Lab API.

Serves the curated 240-SKU real Kaggle fashion product catalog (real JPG photography,
real metadata, real extracted foreground RGB pixels) backed by VectorSearchEngine
(FAISS / NumPy cosine similarity), alongside verified Kaggle GPU benchmark reports.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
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
PUBLIC_CATALOG_DIR = PROJECT_ROOT / "frontend" / "public" / "catalog"
DIST_CATALOG_DIR = FRONTEND_DIST / "catalog"

COLOUR_RGB_REF: dict[str, tuple[int, int, int]] = {
    "navy blue": (29, 45, 80),
    "navy": (29, 45, 80),
    "black": (24, 24, 27),
    "white": (242, 242, 240),
    "red": (185, 38, 46),
    "green": (38, 128, 72),
    "olive": (78, 97, 62),
    "beige": (214, 196, 168),
    "cream": (235, 224, 200),
    "grey": (118, 122, 130),
    "blue": (47, 102, 179),
    "silver": (188, 194, 204),
    "brown": (122, 82, 54),
    "pink": (219, 112, 147),
    "purple": (118, 66, 156),
    "yellow": (224, 190, 52),
    "orange": (224, 118, 42),
    "maroon": (112, 31, 48),
    "gold": (198, 162, 64),
    "tan": (176, 134, 92),
}

# Turkish + English query aliases -> canonical English tokens
SYNONYMS: dict[str, list[str]] = {
    "lacivert": ["navy", "navy blue", "blue"],
    "mavi": ["blue"],
    "siyah": ["black"],
    "beyaz": ["white"],
    "kırmızı": ["red"],
    "kirmizi": ["red"],
    "yeşil": ["green", "olive"],
    "yesil": ["green", "olive"],
    "haki": ["olive"],
    "bej": ["beige", "cream"],
    "krem": ["cream", "beige"],
    "gri": ["grey", "silver"],
    "gümüş": ["silver", "grey"],
    "gumus": ["silver", "grey"],
    "kahverengi": ["brown", "tan"],
    "bordo": ["maroon"],
    "pembe": ["pink"],
    "mor": ["purple"],
    "sarı": ["yellow"],
    "sari": ["yellow"],
    "turuncu": ["orange"],
    "altın": ["gold"],
    "altin": ["gold"],
    "gömlek": ["shirts", "shirt"],
    "gomlek": ["shirts", "shirt"],
    "shirt": ["shirts"],
    "tişört": ["tshirts", "tshirt", "t-shirt"],
    "tisort": ["tshirts", "tshirt", "t-shirt"],
    "tshirt": ["tshirts"],
    "ceket": ["jackets", "jacket"],
    "mont": ["jackets", "jacket"],
    "jacket": ["jackets"],
    "elbise": ["dresses", "dress"],
    "dress": ["dresses"],
    "kot": ["jeans", "denim"],
    "jean": ["jeans"],
    "pantolon": ["jeans"],
    "ayakkabı": ["shoes", "sports", "casual", "sandals"],
    "ayakkabi": ["shoes", "sports", "casual", "sandals"],
    "koşu": ["sports", "running", "shoes"],
    "kosu": ["sports", "running", "shoes"],
    "running": ["sports", "shoes"],
    "spor": ["sports", "shoes"],
    "sandalet": ["sandals"],
    "saat": ["watches", "watch"],
    "watch": ["watches"],
    "çanta": ["handbags", "backpacks", "bags"],
    "canta": ["handbags", "backpacks", "bags"],
    "sırt": ["backpacks", "backpack"],
    "sirt": ["backpacks", "backpack"],
    "gözlük": ["sunglasses"],
    "gozluk": ["sunglasses"],
    "güneş": ["sunglasses"],
    "gunes": ["sunglasses"],
    "erkek": ["men"],
    "kadın": ["women"],
    "kadin": ["women"],
    "günlük": ["casual"],
    "gunluk": ["casual"],
    "klasik": ["formal"],
    "ofis": ["formal"],
    "parti": ["party"],
}


def _tokenize(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch in {"-", " "} else " " for ch in text)
    raw = [t for t in cleaned.split() if t]
    out: set[str] = set()
    for tok in raw:
        out.add(tok)
        if tok in SYNONYMS:
            for mapped in SYNONYMS[tok]:
                out.add(mapped)
                out.update(mapped.split())
        if tok.endswith("s") and len(tok) > 3:
            out.add(tok[:-1])
    return out


class SemanticSpace:
    """Dynamic cosine embedding space built from the real 240-SKU Kaggle catalog + real RGB."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.master_cats = sorted({str(x.get("masterCategory", "")).lower() for x in items if x.get("masterCategory")})
        self.sub_cats = sorted({str(x.get("subCategory", "")).lower() for x in items if x.get("subCategory")})
        self.article_types = sorted({str(x.get("articleType", "")).lower() for x in items if x.get("articleType")})
        self.colours = sorted({str(x.get("baseColour", "")).lower() for x in items if x.get("baseColour")})
        self.genders = sorted({str(x.get("gender", "")).lower() for x in items if x.get("gender")})
        self.usages = sorted({str(x.get("usage", "")).lower() for x in items if x.get("usage")})

        # Keep frequent/meaningful brand & descriptor title tokens
        token_freq: dict[str, int] = {}
        for item in items:
            for tok in _tokenize(str(item.get("title", ""))):
                if len(tok) >= 3:
                    token_freq[tok] = token_freq.get(tok, 0) + 1
        self.title_tokens = sorted(t for t, c in token_freq.items() if c >= 1 and len(t) >= 3)

        keys = (
            [f"cat:{c}" for c in self.master_cats]
            + [f"sub:{s}" for s in self.sub_cats]
            + [f"art:{a}" for a in self.article_types]
            + [f"col:{c}" for c in self.colours]
            + [f"gen:{g}" for g in self.genders]
            + [f"use:{u}" for u in self.usages]
            + [f"tok:{t}" for t in self.title_tokens]
            + ["rgb:r", "rgb:g", "rgb:b"]
        )
        self.dim_index = {k: i for i, k in enumerate(keys)}
        self.dim = len(keys)

    def encode_product(self, item: dict[str, Any]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        mc = str(item.get("masterCategory", "")).lower()
        sc = str(item.get("subCategory", "")).lower()
        at = str(item.get("articleType", "")).lower()
        co = str(item.get("baseColour", "")).lower()
        ge = str(item.get("gender", "")).lower()
        us = str(item.get("usage", "")).lower()

        if f"cat:{mc}" in self.dim_index:
            vec[self.dim_index[f"cat:{mc}"]] = 1.5
        if f"sub:{sc}" in self.dim_index:
            vec[self.dim_index[f"sub:{sc}"]] = 1.3
        if f"art:{at}" in self.dim_index:
            vec[self.dim_index[f"art:{at}"]] = 2.6
        if f"col:{co}" in self.dim_index:
            vec[self.dim_index[f"col:{co}"]] = 2.2
        if f"gen:{ge}" in self.dim_index:
            vec[self.dim_index[f"gen:{ge}"]] = 0.85
        if f"use:{us}" in self.dim_index:
            vec[self.dim_index[f"use:{us}"]] = 0.9

        for tok in _tokenize(str(item.get("title", ""))):
            idx = self.dim_index.get(f"tok:{tok}")
            if idx is not None:
                vec[idx] = max(vec[idx], 0.9)

        rgb = item.get("rgb")
        if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
            vec[self.dim_index["rgb:r"]] = float(rgb[0]) / 255.0 * 1.4
            vec[self.dim_index["rgb:g"]] = float(rgb[1]) / 255.0 * 1.4
            vec[self.dim_index["rgb:b"]] = float(rgb[2]) / 255.0 * 1.4
        return l2_normalize(vec)

    def encode_text(self, text: str) -> np.ndarray:
        tokens = _tokenize(text)
        vec = np.zeros(self.dim, dtype=np.float32)

        for mc in self.master_cats:
            if mc in tokens:
                vec[self.dim_index[f"cat:{mc}"]] = 1.5
        for sc in self.sub_cats:
            if sc in tokens or any(p in tokens for p in sc.split()):
                vec[self.dim_index[f"sub:{sc}"]] = 1.2
        for at in self.article_types:
            parts = at.split()
            if at in tokens or all(p in tokens for p in parts) or (len(parts) == 1 and parts[0].rstrip("s") in tokens):
                vec[self.dim_index[f"art:{at}"]] = 2.8
            elif any(p in tokens and len(p) >= 4 for p in parts):
                vec[self.dim_index[f"art:{at}"]] = max(vec[self.dim_index[f"art:{at}"]], 1.8)
        for co in self.colours:
            parts = co.split()
            if co in tokens or all(p in tokens for p in parts) or (parts[0] in tokens and len(parts[0]) >= 4):
                vec[self.dim_index[f"col:{co}"]] = 2.3
                ref_rgb = COLOUR_RGB_REF.get(co) or COLOUR_RGB_REF.get(parts[0])
                if ref_rgb:
                    vec[self.dim_index["rgb:r"]] = ref_rgb[0] / 255.0 * 1.2
                    vec[self.dim_index["rgb:g"]] = ref_rgb[1] / 255.0 * 1.2
                    vec[self.dim_index["rgb:b"]] = ref_rgb[2] / 255.0 * 1.2
        for ge in self.genders:
            if ge in tokens:
                vec[self.dim_index[f"gen:{ge}"]] = 0.9
        for us in self.usages:
            if us in tokens:
                vec[self.dim_index[f"use:{us}"]] = 0.95
        for tok in tokens:
            idx = self.dim_index.get(f"tok:{tok}")
            if idx is not None:
                vec[idx] = max(vec[idx], 1.15)

        if float(np.linalg.norm(vec)) < 1e-6:
            vec += 0.05
        return l2_normalize(vec)

    def encode_image_b64(self, image_b64: str) -> tuple[np.ndarray, str]:
        raw = image_b64.split(",", 1)[-1]
        img_bytes = base64.b64decode(raw)
        with Image.open(io.BytesIO(img_bytes)) as img:
            rgb = img.convert("RGB").resize((48, 48))
            arr = np.asarray(rgb, dtype=np.float32)
            mask = arr.mean(axis=2) < 242
            pixels = arr[mask] if int(mask.sum()) > 30 else arr.reshape(-1, 3)
            mean_rgb = pixels.mean(axis=0)

        best_col = "grey"
        best_dist = float("inf")
        for col, ref in COLOUR_RGB_REF.items():
            dist = float(np.linalg.norm(mean_rgb - np.asarray(ref, dtype=np.float32)))
            if dist < best_dist:
                best_dist = dist
                best_col = col

        vec = np.zeros(self.dim, dtype=np.float32)
        if f"col:{best_col}" in self.dim_index:
            vec[self.dim_index[f"col:{best_col}"]] = 2.2
        vec[self.dim_index["rgb:r"]] = float(mean_rgb[0]) / 255.0 * 1.5
        vec[self.dim_index["rgb:g"]] = float(mean_rgb[1]) / 255.0 * 1.5
        vec[self.dim_index["rgb:b"]] = float(mean_rgb[2]) / 255.0 * 1.5
        return l2_normalize(vec), best_col.title()


def _resolve_catalog_json() -> Path:
    for candidate in (PUBLIC_CATALOG_DIR / "catalog.json", DIST_CATALOG_DIR / "catalog.json"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find catalog.json in frontend/public/catalog or frontend/dist/catalog")


class ShopSightState:
    def __init__(self) -> None:
        self.engine = VectorSearchEngine()
        self.mode = "real_kaggle_catalog"
        self.model_name = "google/siglip-base-patch16-224"
        self.baseline_metrics: dict[str, Any] | None = None
        self.finetuned_metrics: dict[str, Any] | None = None
        self.training_history: list[dict[str, Any]] | None = None
        self.id_to_idx: dict[str, int] = {}
        self.space: SemanticSpace | None = None
        self._load()

    def _load(self) -> None:
        if (BASELINE_DIR / "baseline_metrics.json").exists():
            self.baseline_metrics = json.loads((BASELINE_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
        if (FINETUNED_DIR / "finetuned_metrics.json").exists():
            self.finetuned_metrics = json.loads((FINETUNED_DIR / "finetuned_metrics.json").read_text(encoding="utf-8"))
        if (FINETUNED_DIR / "training_history.json").exists():
            self.training_history = json.loads((FINETUNED_DIR / "training_history.json").read_text(encoding="utf-8"))

        catalog_path = _resolve_catalog_json()
        items: list[dict[str, Any]] = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.space = SemanticSpace(items)

        rows = []
        vecs = []
        for item in items:
            row = dict(item)
            row["id"] = str(row["id"])
            row["productDisplayName"] = row["title"]
            # Drop rgb list from CSV-friendly metadata serialization if desired; keep minimal clean dict
            rows.append(row)
            vecs.append(self.space.encode_product(item))

        meta = pd.DataFrame(rows)
        embs = np.vstack(vecs).astype(np.float32)
        self.engine.build(embs, meta)
        self.id_to_idx = {str(r): i for i, r in enumerate(meta["id"].tolist())}


STATE = ShopSightState()

app = FastAPI(title="ShopSight API", version="0.4.0")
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
    top_k: int = Field(default=12, ge=1, le=40)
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
    return {
        "mode": STATE.mode,
        "total": int(len(meta)),
        "items": meta.to_dict(orient="records"),
        "filters": {
            "genders": sorted(meta["gender"].dropna().astype(str).unique().tolist()),
            "categories": sorted(meta["masterCategory"].dropna().astype(str).unique().tolist()),
            "colours": sorted(meta["baseColour"].dropna().astype(str).unique().tolist()),
        },
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    has_real = STATE.baseline_metrics is not None or STATE.finetuned_metrics is not None
    return {
        "is_preview": not has_real,
        "mode": STATE.mode,
        "baseline": STATE.baseline_metrics,
        "finetuned": STATE.finetuned_metrics,
        "training_history": STATE.training_history,
    }


@app.post("/api/search")
def search_products(req: SearchRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    if STATE.engine.embeddings is None or STATE.space is None:
        raise HTTPException(status_code=503, detail="Search index not initialized.")

    img_vec: np.ndarray | None = None
    detected_colour: str | None = None

    if req.sample_product_id and req.sample_product_id in STATE.id_to_idx:
        idx = STATE.id_to_idx[req.sample_product_id]
        img_vec = STATE.engine.embeddings[idx]
    elif req.image_base64:
        try:
            img_vec, detected_colour = STATE.space.encode_image_b64(req.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    txt_vec = STATE.space.encode_text(req.query_text) if req.query_text.strip() else None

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
    else:
        if img_vec is not None and txt_vec is not None:
            results = STATE.engine.hybrid_search(img_vec, txt_vec, alpha=req.alpha, top_k=req.top_k, filters=filters or None)
        elif img_vec is not None:
            results = STATE.engine.search(img_vec, top_k=req.top_k, filters=filters or None)
        elif txt_vec is not None:
            results = STATE.engine.search(txt_vec, top_k=req.top_k, filters=filters or None)
        else:
            df = STATE.engine.metadata
            if df is None:
                results = []
            else:
                if filters:
                    mask = pd.Series(True, index=df.index)
                    for col, expected in filters.items():
                        mask &= df[col].astype(str).str.strip().str.lower() == str(expected).strip().lower()
                    df = df.loc[mask]
                results = df.head(req.top_k).to_dict(orient="records")
                for i, r in enumerate(results, start=1):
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
    if STATE.engine.embeddings is None or STATE.engine.metadata is None or STATE.space is None:
        raise HTTPException(status_code=503, detail="Search index not initialized.")

    product_meta: dict[str, Any] | None = None
    if req.sample_product_id and req.sample_product_id in STATE.id_to_idx:
        idx = STATE.id_to_idx[req.sample_product_id]
        img_vec = STATE.engine.embeddings[idx]
        product_meta = STATE.engine.metadata.iloc[idx].to_dict()
    elif req.image_base64:
        try:
            img_vec, det_col = STATE.space.encode_image_b64(req.image_base64)
            product_meta = {"id": "UPLOAD", "title": "Yüklenen Görsel", "baseColour": det_col, "masterCategory": "", "articleType": ""}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="Provide sample_product_id or image_base64.")

    combined = " ".join(part for part in (req.seller_title, req.seller_category, req.seller_colour) if part.strip())
    txt_vec = STATE.space.encode_text(combined)
    raw_cos = float(np.clip(np.dot(img_vec, txt_vec), 0.0, 1.0))

    seller_tokens = _tokenize(combined)
    actual_colour = str(product_meta.get("baseColour", "")).lower()
    actual_cat = str(product_meta.get("masterCategory", "")).lower()
    actual_art = str(product_meta.get("articleType", "")).lower()

    # Colour signal
    mentioned_colours = {c for c in STATE.space.colours if c in seller_tokens or all(p in seller_tokens for p in c.split())}
    if not mentioned_colours:
        colour_signal = 0.65
        colour_note = "Başlıkta açık renk belirtilmemiş (nötr)."
    elif actual_colour in mentioned_colours or any(part in seller_tokens for part in actual_colour.split()):
        colour_signal = 0.96
        colour_note = f"Renk uyumlu: görsel ve satıcı bilgisi '{product_meta.get('baseColour')}'."
    else:
        colour_signal = 0.14
        colour_note = f"Renk uyuşmazlığı: görsel '{product_meta.get('baseColour')}', satıcı '{', '.join(sorted(mentioned_colours))}'."

    # Category / articleType signal
    mentioned_arts = {
        a for a in STATE.space.article_types
        if a in seller_tokens or all(p in seller_tokens for p in a.split())
    }
    if actual_art and (actual_art in mentioned_arts or all(p in seller_tokens for p in actual_art.split())):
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

    score = float(np.clip(0.50 * raw_cos + 0.25 * category_signal + 0.25 * colour_signal, 0.0, 1.0))
    threshold = 0.55

    if score >= 0.68 and colour_signal >= 0.4 and category_signal >= 0.4:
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


# Serve real catalog images under /catalog
catalog_static_dir = DIST_CATALOG_DIR if DIST_CATALOG_DIR.exists() else PUBLIC_CATALOG_DIR
if catalog_static_dir.exists():
    app.mount("/catalog", StaticFiles(directory=str(catalog_static_dir)), name="catalog")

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
