"""ShopSight Phase 4: Multi-Domain Contrastive Fine-Tuning of SigLIP (Kaggle GPU T4 x2).

Combines 4 e-commerce domains into a balanced unified schema (~10K products) and runs
Zero-Shot baseline vs Selective-Layer Contrastive Fine-Tuning of
`google/siglip-base-patch16-224` on Kaggle Cloud GPU (`cuda:0`, FP16):
  - Fashion (`paramaggarwal/fashion-product-images-small`, 3,500 stratified items)
  - Electronics (`lokeshparab/amazon-products-dataset`: Headphones, Speakers, Cameras, All Electronics)
  - Home & Kitchen (`lokeshparab/amazon-products-dataset`: Kitchen Appliances, Home Decor, Furniture)
  - Beauty & Care (`lokeshparab/amazon-products-dataset`: Luxury Beauty, Beauty & Grooming, Make-up)

After training & held-out evaluation, encodes all 209 live ShopSight HD catalog photos
with the Fine-Tuned Multi-Domain SigLIP vision encoder (768-d L2-normalized vectors) and
exports exact cosine top-16 visual neighbors for live "Benzerlerini Bul".

Outputs:
  - /kaggle/working/multidomain_metrics.json (overall + per-domain + mismatch + training history)
  - /kaggle/working/catalog_siglip_neighbors.json (209-SKU fine-tuned SigLIP visual neighbors)
  - Compact stdout markers: MULTIDOMAIN_METRICS_JSON=... and SIGLIP_NEIGHBORS_CHUNK_<i>=...
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import random
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from requests.adapters import HTTPAdapter
from torch.utils.data import DataLoader, Dataset

MODEL_NAME = "google/siglip-base-patch16-224"
EPOCHS = 3
BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 2  # Effective batch size = 128
EVAL_IMAGE_BATCH = 128
EVAL_TEXT_BATCH = 256
NUM_WORKERS = 4
PREFETCH_FACTOR = 4
LEARNING_RATE = 1.5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
UNFREEZE_TOP_LAYERS = 3
SEED = 42
VAL_RATIO = 0.10
TEST_RATIO = 0.10

FASHION_SAMPLE_MAX = 3500
CATALOG_RAW_BASE = (
    "https://raw.githubusercontent.com/BatuhanTNK/shopsight-multimodal-search/main/frontend/public/catalog"
)

WORK_DIR = Path("/kaggle/working")
MD_IMAGES_DIR = WORK_DIR / "multidomain_images"
LIVE_IMAGES_DIR = WORK_DIR / "live_catalog_images"
OUT_METRICS_JSON = WORK_DIR / "multidomain_metrics.json"
OUT_NEIGHBORS_JSON = WORK_DIR / "catalog_siglip_neighbors.json"

# (csv_name, target_count, domain, masterCategory, subCategory, articleType, usage)
AMAZON_SPECS = [
    ("Headphones.csv", 700, "Electronics", "Electronics", "Audio", "Headphones", "Tech"),
    ("Speakers.csv", 600, "Electronics", "Electronics", "Audio", "Speakers", "Tech"),
    ("Cameras.csv", 600, "Electronics", "Electronics", "Photography", "Cameras", "Tech"),
    ("All Electronics.csv", 700, "Electronics", "Electronics", "Computers & Smart Tech", "Smart Devices", "Tech"),
    ("Kitchen and Home Appliances.csv", 1000, "Home & Kitchen", "Home & Kitchen", "Kitchen Appliances", "Kitchen Appliances", "Home"),
    ("Home Dcor.csv", 700, "Home & Kitchen", "Home & Kitchen", "Home & Furniture", "Home Decor", "Home"),
    ("Furniture.csv", 700, "Home & Kitchen", "Home & Kitchen", "Home & Furniture", "Furniture", "Home"),
    ("Luxury Beauty.csv", 600, "Beauty & Care", "Beauty & Care", "Skincare", "Skincare", "Beauty"),
    ("Beauty and Grooming.csv", 800, "Beauty & Care", "Beauty & Care", "Skincare", "Personal Care", "Beauty"),
    ("Make-up.csv", 800, "Beauty & Care", "Beauty & Care", "Makeup & Fragrance", "Makeup & Fragrance", "Beauty"),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_session(pool_size: int = 32) -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=1)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        }
    )
    return session


def clean_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def normalize_amazon_url(url: str) -> str:
    # Keep fast _AC_UL320_ thumbnails (320px > 224px SigLIP input size), strip IMAGERENDERING shard path
    return re.sub(r"/W/IMAGERENDERING_[^/]+", "", url.strip())


def build_rich_text(row: pd.Series) -> str:
    domain = clean_str(row.get("domain"))
    title = clean_str(row.get("productDisplayName"))
    colour = clean_str(row.get("baseColour"))
    article_type = clean_str(row.get("articleType"))
    usage = clean_str(row.get("usage"))
    parts = [p for p in (domain, article_type, colour) if p and p.lower() not in title.lower()]
    head = " ".join(parts).strip()
    base = f"{head} {title}".strip() if head and title else (head or title)
    return f"{base} ({usage})" if usage and usage.lower() not in base.lower() else base


def load_fashion_subset(input_root: Path, max_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    matches = sorted(input_root.rglob("styles.csv"))
    if not matches:
        raise FileNotFoundError(f"styles.csv not found under {input_root}")
    styles_path = min(matches, key=lambda p: len(p.parts))
    images_dir = styles_path.parent / "images"
    df = pd.read_csv(styles_path, on_bad_lines="skip")
    df["id"] = df["id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    for col in ("gender", "masterCategory", "subCategory", "articleType", "baseColour", "season", "usage", "productDisplayName"):
        df[col] = df[col].map(clean_str) if col in df.columns else ""
    df["image_path"] = df["id"].map(lambda i: str(images_dir / f"{i}.jpg"))
    df = df.loc[df["image_path"].map(lambda p: Path(p).exists()) & (df["productDisplayName"] != "")].copy()
    if len(df) > max_rows:
        idx = rng.choice(len(df), size=max_rows, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
    df["domain"] = "Fashion"
    df["rich_text"] = df.apply(build_rich_text, axis=1)
    return df[
        [
            "id",
            "domain",
            "masterCategory",
            "subCategory",
            "articleType",
            "baseColour",
            "gender",
            "usage",
            "season",
            "productDisplayName",
            "image_path",
            "rich_text",
        ]
    ]


def _download_one(session: requests.Session, url: str, out_path: Path, max_side: int = 256) -> bool:
    if out_path.exists():
        return True
    try:
        resp = session.get(url, timeout=6)
        if resp.status_code != 200 or len(resp.content) < 512:
            return False
        with Image.open(io.BytesIO(resp.content)) as im:
            im = im.convert("RGB")
            if max(im.size) < 120:
                return False
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            im.save(out_path, format="JPEG", quality=85)
        return True
    except Exception:
        return False


def load_amazon_multidomain(input_root: Path, rng: np.random.Generator) -> pd.DataFrame:
    MD_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session(pool_size=32)
    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    t_dl = time.perf_counter()

    for csv_name, target, domain, master_cat, sub_cat, art_type, usage in AMAZON_SPECS:
        matches = sorted(input_root.rglob(csv_name))
        if not matches:
            print(f"Warning: {csv_name} not found under {input_root}; skipping.", flush=True)
            continue
        df = pd.read_csv(matches[0], on_bad_lines="skip")
        if "name" not in df.columns or "image" not in df.columns:
            continue
        df = df.dropna(subset=["name", "image"]).copy()
        df["name"] = df["name"].astype(str).str.strip()
        df["image"] = df["image"].astype(str).str.strip()
        df = df.loc[(df["name"].str.len() >= 15) & (df["image"].str.startswith("http"))].copy()
        if df.empty:
            continue
        # Oversample slightly to absorb occasional HTTP failures
        sample_n = min(len(df), int(target * 1.45))
        pick = rng.choice(len(df), size=sample_n, replace=False)
        df = df.iloc[pick]

        tasks = []
        for row in df.itertuples(index=False):
            url = normalize_amazon_url(str(row.image))
            if "m.media-amazon.com" not in url:
                continue
            digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
            item_id = f"amz_{digest}"
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            out_path = MD_IMAGES_DIR / f"{item_id}.jpg"
            tasks.append((item_id, str(row.name), url, out_path))

        added = 0
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = {pool.submit(_download_one, session, t[2], t[3]): t for t in tasks}
            for fut in as_completed(futs):
                if added >= target:
                    continue
                if not fut.result():
                    continue
                item_id, title, _, out_path = futs[fut]
                records.append(
                    {
                        "id": item_id,
                        "domain": domain,
                        "masterCategory": master_cat,
                        "subCategory": sub_cat,
                        "articleType": art_type,
                        "baseColour": "",
                        "gender": "Unisex",
                        "usage": usage,
                        "season": "All Season",
                        "productDisplayName": title[:160],
                        "image_path": str(out_path),
                    }
                )
                added += 1
        print(f"  Amazon [{domain}] {csv_name}: {added}/{target} images ready", flush=True)

    print(f"Amazon multi-domain download finished in {time.perf_counter() - t_dl:.1f}s ({len(records)} items)", flush=True)
    out_df = pd.DataFrame(records)
    if out_df.empty:
        return out_df
    out_df = out_df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    out_df["rich_text"] = out_df.apply(build_rich_text, axis=1)
    return out_df


def create_stratified_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    splits = np.full(len(out), "train", dtype=object)
    strata = (out["domain"].astype(str) + "::" + out["articleType"].astype(str)).to_numpy()
    for label in np.unique(strata):
        idxs = np.flatnonzero(strata == label)
        if len(idxs) < 5:
            continue
        rng.shuffle(idxs)
        n_test = max(1, int(round(len(idxs) * TEST_RATIO)))
        n_val = max(1, int(round(len(idxs) * VAL_RATIO)))
        while n_test + n_val >= len(idxs):
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        splits[idxs[:n_test]] = "test"
        splits[idxs[n_test : n_test + n_val]] = "val"
    out["split"] = splits
    return out


def get_image_hw_norm(image_processor) -> tuple[int, int, np.ndarray, np.ndarray]:
    size = image_processor.size
    if hasattr(size, "height") and hasattr(size, "width"):
        h, w = int(size.height), int(size.width)
    elif isinstance(size, dict):
        h = int(size.get("height", size.get("shortest_edge", 224)))
        w = int(size.get("width", size.get("shortest_edge", 224)))
    else:
        h = w = int(size)
    mean = np.asarray(image_processor.image_mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(image_processor.image_std, dtype=np.float32).reshape(3, 1, 1)
    return h, w, mean, std


class FastSigLIPDataset(Dataset):
    def __init__(self, image_paths: list[str], input_ids: torch.Tensor, h: int, w: int, mean: np.ndarray, std: np.ndarray) -> None:
        self.image_paths = image_paths
        self.input_ids = input_ids
        self.h = h
        self.w = w
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as im:
            rgb = im.convert("RGB").resize((self.w, self.h), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = (arr.transpose(2, 0, 1) - self.mean) / self.std
        return torch.from_numpy(arr), self.input_ids[idx]


class FastImageDataset(Dataset):
    def __init__(self, image_paths: list[str], h: int, w: int, mean: np.ndarray, std: np.ndarray) -> None:
        self.image_paths = image_paths
        self.h = h
        self.w = w
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.image_paths[idx]) as im:
            rgb = im.convert("RGB").resize((self.w, self.h), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = (arr.transpose(2, 0, 1) - self.mean) / self.std
        return torch.from_numpy(arr)


def unwrap_feature_tensor(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]


@torch.no_grad()
def encode_images_only(
    model, image_paths: list[str], h: int, w: int, mean: np.ndarray, std: np.ndarray, device: torch.device
) -> np.ndarray:
    model.eval()
    img_ds = FastImageDataset(image_paths, h, w, mean, std)
    img_loader = DataLoader(img_ds, batch_size=EVAL_IMAGE_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    chunks = []
    for batch in img_loader:
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
            feats = unwrap_feature_tensor(model.get_image_features(pixel_values=batch))
            feats = F.normalize(feats.float(), dim=-1)
        chunks.append(feats.cpu().numpy())
    return l2_normalize(np.vstack(chunks))


@torch.no_grad()
def encode_split(
    model, tokenizer, df: pd.DataFrame, h: int, w: int, mean: np.ndarray, std: np.ndarray, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    img_embs = encode_images_only(model, df["image_path"].tolist(), h, w, mean, std, device)
    texts = df["rich_text"].tolist()
    txt_chunks = []
    for start in range(0, len(texts), EVAL_TEXT_BATCH):
        enc = tokenizer(
            texts[start : start + EVAL_TEXT_BATCH],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
            feats = unwrap_feature_tensor(model.get_text_features(input_ids=input_ids))
            feats = F.normalize(feats.float(), dim=-1)
        txt_chunks.append(feats.cpu().numpy())
    txt_embs = l2_normalize(np.vstack(txt_chunks))
    return img_embs, txt_embs


def compute_retrieval(q_embs: np.ndarray, g_embs: np.ndarray) -> dict[str, float]:
    n = len(q_embs)
    r1 = r5 = r10 = mrr = 0.0
    for start in range(0, n, 512):
        end = min(start + 512, n)
        sims = q_embs[start:end] @ g_embs.T
        order = np.argsort(-sims, axis=1)[:, :10]
        targets = np.arange(start, end)[:, None]
        matches = order == targets
        r1 += float(matches[:, :1].any(axis=1).sum())
        r5 += float(matches[:, :5].any(axis=1).sum())
        r10 += float(matches[:, :10].any(axis=1).sum())
        _, hit_cols = np.where(matches)
        mrr += float((1.0 / (hit_cols + 1)).sum())
    return {
        "recall@1": round(r1 / n, 4),
        "recall@5": round(r5 / n, 4),
        "recall@10": round(r10 / n, 4),
        "mrr@10": round(mrr / n, 4),
    }


def compute_visual_search(img_embs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    n = len(img_embs)
    hit1 = 0.0
    p5 = 0.0
    sims = img_embs @ img_embs.T
    np.fill_diagonal(sims, -1e9)
    topk = np.argsort(-sims, axis=1)[:, :5]
    for i in range(n):
        row_labels = labels[topk[i]]
        matches = (row_labels == labels[i]).astype(np.float32)
        hit1 += float(matches[0])
        p5 += float(matches.mean())
    return {
        "hit@1": round(hit1 / n, 4),
        "precision@5": round(p5 / n, 4),
    }


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    auc = (ranks[labels == 1].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _pr_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores)
    y = labels[order]
    n_pos = float(y.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def _best_f1(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    thresholds = np.quantile(scores, np.linspace(0.05, 0.95, 91))
    best_f1 = 0.0
    best_th = 0.0
    for th in thresholds:
        preds = (scores >= th).astype(np.float64)
        tp = float(((preds == 1) & (labels == 1)).sum())
        fp = float(((preds == 1) & (labels == 0)).sum())
        fn = float(((preds == 0) & (labels == 1)).sum())
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_f1, best_th


def compute_mismatch_suite(img_embs: np.ndarray, txt_embs: np.ndarray, domains: np.ndarray, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(img_embs)
    pos_scores = np.sum(img_embs * txt_embs, axis=1)
    hard_scores = np.zeros(n, dtype=np.float32)
    easy_scores = np.zeros(n, dtype=np.float32)

    for i in range(n):
        same_dom = np.flatnonzero((domains == domains[i]) & (np.arange(n) != i))
        diff_dom = np.flatnonzero(domains != domains[i])
        hj = int(rng.choice(same_dom if len(same_dom) > 0 else np.delete(np.arange(n), i)))
        ej = int(rng.choice(diff_dom if len(diff_dom) > 0 else np.delete(np.arange(n), i)))
        hard_scores[i] = float(np.dot(img_embs[i], txt_embs[hj]))
        easy_scores[i] = float(np.dot(img_embs[i], txt_embs[ej]))

    all_neg = np.concatenate([hard_scores[: n // 2], easy_scores[n // 2 :]])
    overall_scores = np.concatenate([pos_scores, all_neg])
    overall_labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(all_neg))])
    f1, th = _best_f1(overall_scores, overall_labels)

    hard_all = np.concatenate([pos_scores, hard_scores])
    hard_lbl = np.concatenate([np.ones(n), np.zeros(n)])
    easy_all = np.concatenate([pos_scores, easy_scores])
    easy_lbl = np.concatenate([np.ones(n), np.zeros(n)])

    return {
        "overall": {
            "roc_auc": round(_roc_auc_binary(overall_scores, overall_labels), 4),
            "pr_auc": round(_pr_auc_binary(overall_scores, overall_labels), 4),
            "best_f1": round(f1, 4),
            "best_threshold": round(th, 4),
        },
        "hard_negative_roc_auc": round(_roc_auc_binary(hard_all, hard_lbl), 4),
        "cross_domain_roc_auc": round(_roc_auc_binary(easy_all, easy_lbl), 4),
        "mean_cosine_by_type": {
            "positive": round(float(pos_scores.mean()), 4),
            "hard_negative": round(float(hard_scores.mean()), 4),
            "easy_negative": round(float(easy_scores.mean()), 4),
        },
    }


def compute_per_domain_metrics(img_embs: np.ndarray, txt_embs: np.ndarray, domains: np.ndarray) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for dom in sorted(np.unique(domains)):
        mask = domains == dom
        if int(mask.sum()) < 5:
            continue
        m = compute_retrieval(txt_embs[mask], img_embs[mask])
        m["count"] = int(mask.sum())
        out[str(dom)] = m
    return out


def evaluate_full(img_embs: np.ndarray, txt_embs: np.ndarray, test_df: pd.DataFrame) -> dict:
    domains = test_df["domain"].to_numpy()
    art_types = test_df["articleType"].to_numpy()
    return {
        "text_to_image": compute_retrieval(txt_embs, img_embs),
        "image_to_text": compute_retrieval(img_embs, txt_embs),
        "visual_search_articleType": compute_visual_search(img_embs, art_types),
        "per_domain": compute_per_domain_metrics(img_embs, txt_embs, domains),
        "mismatch_detection": compute_mismatch_suite(img_embs, txt_embs, domains, SEED),
    }


def configure_trainable_layers(model, unfreeze_top: int) -> tuple[int, int]:
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if any(k in name for k in ("logit_scale", "logit_bias", "post_layernorm", "final_layer_norm", "head.")):
            p.requires_grad = True
    for encoder_layers in (
        model.vision_model.encoder.layers,
        model.text_model.encoder.layers,
    ):
        for layer in encoder_layers[-unfreeze_top:]:
            for p in layer.parameters():
                p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def extract_live_catalog_neighbors(model, h: int, w: int, mean: np.ndarray, std: np.ndarray, device: torch.device) -> None:
    print("Fetching live 209-SKU catalog from GitHub for SigLIP-768 visual neighbor extraction...", flush=True)
    LIVE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session(pool_size=24)
    cat_resp = session.get(f"{CATALOG_RAW_BASE}/catalog.json", timeout=15)
    cat_resp.raise_for_status()
    catalog_items = cat_resp.json()

    tasks = []
    for item in catalog_items:
        item_id = str(item["id"])
        rel = str(item["image_url"]).lstrip("./")  # catalog/images/<name>.jpg
        fname = Path(rel).name
        url = f"{CATALOG_RAW_BASE}/images/{fname}"
        out_path = LIVE_IMAGES_DIR / fname
        tasks.append((item_id, url, out_path))

    valid_ids: list[str] = []
    valid_paths: list[str] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(_download_one, session, url, out_path, 288): (item_id, out_path) for item_id, url, out_path in tasks}
        for fut in as_completed(futs):
            item_id, out_path = futs[fut]
            if fut.result():
                valid_ids.append(item_id)
                valid_paths.append(str(out_path))

    print(f"Downloaded {len(valid_ids)}/{len(catalog_items)} live catalog images; encoding with Fine-Tuned SigLIP...", flush=True)
    embs = encode_images_only(model, valid_paths, h, w, mean, std, device)
    sims = embs @ embs.T

    neighbors: dict[str, list[list]] = {}
    top_k = min(20, len(valid_ids))
    for i, item_id in enumerate(valid_ids):
        order = np.argsort(-sims[i])[:top_k]
        # Keep [neighbor_id, rounded_cosine_score]
        pairs = [[valid_ids[j], round(float(max(0.0, min(1.0, sims[i, j]))), 4)] for j in order]
        neighbors[item_id] = pairs

    OUT_NEIGHBORS_JSON.write_text(json.dumps(neighbors, separators=(",", ":")), encoding="utf-8")
    raw_bytes = json.dumps(neighbors, separators=(",", ":")).encode("utf-8")
    b64 = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode("ascii")
    chunk_size = 3200
    n_chunks = math.ceil(len(b64) / chunk_size)
    print(f"SIGLIP_NEIGHBORS_COUNT={len(neighbors)}", flush=True)
    print(f"SIGLIP_NEIGHBORS_CHUNKS={n_chunks}", flush=True)
    for c_idx in range(n_chunks):
        chunk = b64[c_idx * chunk_size : (c_idx + 1) * chunk_size]
        print(f"SIGLIP_NEIGHBORS_CHUNK_{c_idx}={chunk}", flush=True)
    print("SIGLIP_NEIGHBORS_END", flush=True)


def main() -> None:
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    t0 = time.perf_counter()
    seed_everything(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPUs: {torch.cuda.device_count()}", flush=True)

    rng = np.random.default_rng(SEED)
    input_root = Path("/kaggle/input")
    fashion_df = load_fashion_subset(input_root, FASHION_SAMPLE_MAX, rng)
    amazon_df = load_amazon_multidomain(input_root, rng)
    catalog_df = (
        pd.concat([fashion_df, amazon_df], ignore_index=True)
        .drop_duplicates(subset=["id"])
        .reset_index(drop=True)
    )
    catalog_df = create_stratified_splits(catalog_df, seed=SEED)

    train_df = catalog_df.loc[catalog_df["split"] == "train"].reset_index(drop=True)
    val_df = catalog_df.loc[catalog_df["split"] == "val"].reset_index(drop=True)
    test_df = catalog_df.loc[catalog_df["split"] == "test"].reset_index(drop=True)
    print(f"Multi-Domain Catalog: {len(catalog_df)} | train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)
    print("Domain counts:", catalog_df["domain"].value_counts().to_dict(), flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    h, w, mean, std = get_image_hw_norm(processor.image_processor)

    # Zero-shot evaluation on held-out multi-domain test set
    t_zs = time.perf_counter()
    zs_img, zs_txt = encode_split(model, tokenizer, test_df, h, w, mean, std, device)
    zs_metrics = evaluate_full(zs_img, zs_txt, test_df)
    print(f"Zero-Shot Eval ({time.perf_counter() - t_zs:.1f}s):", json.dumps(zs_metrics), flush=True)

    # Selective-layer Contrastive Fine-Tuning
    trainable, total = configure_trainable_layers(model, UNFREEZE_TOP_LAYERS)
    print(f"Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)", flush=True)

    train_ids = tokenizer(
        train_df["rich_text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )["input_ids"]
    train_ds = FastSigLIPDataset(train_df["image_path"].tolist(), train_ids, h, w, mean, std)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=True,
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    total_steps = max(1, (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS)
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    skipped_nan = 0
    for epoch in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        steps_in_ep = 0
        for step, (pixel_values, input_ids) in enumerate(train_loader, start=1):
            pixel_values = pixel_values.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
                outputs = model(pixel_values=pixel_values, input_ids=input_ids, return_loss=True)
                loss = outputs.loss / GRAD_ACCUM_STEPS
            if not torch.isfinite(loss):
                skipped_nan += 1
                continue
            scaler.scale(loss).backward()
            loss_sum += float(loss.item() * GRAD_ACCUM_STEPS)
            steps_in_ep += 1

            if step % GRAD_ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_img, val_txt = encode_split(model, tokenizer, val_df, h, w, mean, std, device)
        val_t2i = compute_retrieval(val_txt, val_img)
        ep_info = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, steps_in_ep), 4),
            "val_text_to_image": val_t2i,
            "elapsed_seconds": round(time.perf_counter() - t_ep, 1),
        }
        history.append(ep_info)
        print(f"Epoch {epoch}/{EPOCHS}: {json.dumps(ep_info)}", flush=True)

    # Final held-out test evaluation
    ft_img, ft_txt = encode_split(model, tokenizer, test_df, h, w, mean, std, device)
    ft_metrics = evaluate_full(ft_img, ft_txt, test_df)

    report = {
        "model_name": MODEL_NAME,
        "experiment": "multidomain_siglip_contrastive",
        "catalog_size": int(len(catalog_df)),
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "test_size": int(len(test_df)),
        "domain_counts": {str(k): int(v) for k, v in catalog_df["domain"].value_counts().to_dict().items()},
        "training_config": {
            "epochs": EPOCHS,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
            "learning_rate": LEARNING_RATE,
            "unfreeze_top_layers": UNFREEZE_TOP_LAYERS,
            "trainable_params": trainable,
            "total_params": total,
            "skipped_nan_batches": skipped_nan,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "zero_shot": zs_metrics,
        "finetuned": ft_metrics,
        "training_history": history,
    }
    OUT_METRICS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MULTIDOMAIN_METRICS_JSON=" + json.dumps(report), flush=True)

    # Encode all 209 live catalog HD photos with Fine-Tuned Multi-Domain SigLIP
    extract_live_catalog_neighbors(model, h, w, mean, std, device)
    print(f"ALL DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
