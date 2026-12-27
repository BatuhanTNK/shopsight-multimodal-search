"""ShopSight Phase 4: Multi-Domain Contrastive Fine-Tuning of SigLIP (Kaggle GPU T4 x2).

Combines 4 e-commerce domains into a unified schema and runs Zero-Shot baseline vs
Selective-Layer Contrastive Fine-Tuning of `google/siglip-base-patch16-224`:
  - Fashion (`paramaggarwal/fashion-product-images-small`)
  - Electronics (`lokeshparab/amazon-products-dataset`: Headphones, Speakers, Cameras, All Electronics)
  - Home & Kitchen (`lokeshparab/amazon-products-dataset`: Kitchen Appliances, Home Decor, Furniture)
  - Beauty & Care (`lokeshparab/amazon-products-dataset`: Luxury Beauty, Beauty & Grooming, Make-up)

Designed strictly for Kaggle cloud GPU (`GPU T4 x2` with internet enabled).
Includes Phase 3 throughput optimizations:
  - Fast PIL Lanczos + NumPy preprocessing matching processor.image_processor (SizeDict-safe)
  - Pre-tokenized texts stored once in RAM
  - DataLoader with num_workers=4, prefetch_factor=4, persistent_workers=True
  - Selective unfreezing of top 3 vision & text encoder layers + final norms/heads + logit_scale/bias
  - FP16 mixed precision + gradient accumulation (effective batch 128) + cosine LR + warmup

Outputs:
  - /kaggle/working/multidomain_metrics.json (overall + per-domain Recall@1/5/10 & cross-domain mismatch ROC-AUC)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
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

# Balanced sampling targets for fast T4 multi-domain training
FASHION_SAMPLE_MAX = 6000
AMAZON_PER_SPEC_TARGET = 1200

WORK_DIR = Path("/kaggle/working")
MD_IMAGES_DIR = WORK_DIR / "multidomain_images"
OUT_METRICS_JSON = WORK_DIR / "multidomain_metrics.json"

AMAZON_SPECS = [
    ("Headphones.csv", "Electronics", "Electronics", "Audio", "Headphones", "Tech"),
    ("Speakers.csv", "Electronics", "Electronics", "Audio", "Speakers", "Tech"),
    ("Cameras.csv", "Electronics", "Electronics", "Photography", "Cameras", "Tech"),
    ("All Electronics.csv", "Electronics", "Electronics", "Computers & Smart Tech", "Smart Devices", "Tech"),
    ("Kitchen and Home Appliances.csv", "Home & Kitchen", "Home & Kitchen", "Kitchen Appliances", "Kitchen Appliances", "Home"),
    ("Home Dcor.csv", "Home & Kitchen", "Home & Kitchen", "Home & Furniture", "Home Decor", "Home"),
    ("Furniture.csv", "Home & Kitchen", "Home & Kitchen", "Home & Furniture", "Furniture", "Home"),
    ("Luxury Beauty.csv", "Beauty & Care", "Beauty & Care", "Skincare", "Skincare", "Beauty"),
    ("Beauty and Grooming.csv", "Beauty & Care", "Beauty & Care", "Skincare", "Skincare", "Beauty"),
    ("Make-up.csv", "Beauty & Care", "Beauty & Care", "Makeup & Fragrance", "Makeup & Fragrance", "Beauty"),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def normalize_amazon_url(url: str) -> str:
    cleaned = re.sub(r"/W/IMAGERENDERING_[^/]+", "", url.strip())
    for tok in ("_AC_UL320_", "_UL320_", "_UX320_", "_SX300_", "_SY300_"):
        cleaned = cleaned.replace(tok, "_AC_SL400_")
    return cleaned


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
        ["id", "domain", "masterCategory", "subCategory", "articleType", "baseColour", "gender", "usage", "season", "productDisplayName", "image_path", "rich_text"]
    ]


def _download_one(url: str, out_path: Path) -> bool:
    if out_path.exists():
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = resp.read()
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            im.thumbnail((288, 288), Image.Resampling.LANCZOS)
            im.save(out_path, format="JPEG", quality=85)
        return True
    except Exception:
        return False


def load_amazon_multidomain(input_root: Path, per_spec: int, rng: np.random.Generator) -> pd.DataFrame:
    MD_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []

    for csv_name, domain, master_cat, sub_cat, art_type, usage in AMAZON_SPECS:
        matches = sorted(input_root.rglob(csv_name))
        if not matches:
            print(f"Warning: {csv_name} not found under {input_root}; skipping.")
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
        if len(df) > per_spec * 2:
            pick = rng.choice(len(df), size=per_spec * 2, replace=False)
            df = df.iloc[pick]

        tasks = []
        for row in df.itertuples(index=False):
            raw_url = str(row.image)
            url = normalize_amazon_url(raw_url)
            if "m.media-amazon.com" not in url:
                continue
            digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
            out_path = MD_IMAGES_DIR / f"amz_{digest}.jpg"
            tasks.append((digest, str(row.name), url, out_path))

        added = 0
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_download_one, t[2], t[3]): t for t in tasks}
            for fut in as_completed(futs):
                if added >= per_spec:
                    continue
                if not fut.result():
                    continue
                digest, title, _, out_path = futs[fut]
                records.append(
                    {
                        "id": f"amz_{digest}",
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
        print(f"  Amazon [{domain}] {csv_name}: {added} images ready")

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
            n_val = max(1, n_val - 1) if n_val > 1 else n_val
            if n_test + n_val >= len(idxs) and n_test > 1:
                n_test -= 1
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
def encode_split(model, tokenizer, df: pd.DataFrame, h: int, w: int, mean: np.ndarray, std: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    img_ds = FastImageDataset(df["image_path"].tolist(), h, w, mean, std)
    img_loader = DataLoader(img_ds, batch_size=EVAL_IMAGE_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    img_chunks = []
    for batch in img_loader:
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
            feats = unwrap_feature_tensor(model.get_image_features(pixel_values=batch))
            feats = F.normalize(feats.float(), dim=-1)
        img_chunks.append(feats.cpu().numpy())
    img_embs = np.vstack(img_chunks)

    texts = df["rich_text"].tolist()
    txt_chunks = []
    for start in range(0, len(texts), EVAL_TEXT_BATCH):
        enc = tokenizer(texts[start : start + EVAL_TEXT_BATCH], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
            feats = unwrap_feature_tensor(model.get_text_features(input_ids=input_ids))
            feats = F.normalize(feats.float(), dim=-1)
        txt_chunks.append(feats.cpu().numpy())
    txt_embs = np.vstack(txt_chunks)
    return l2_normalize(img_embs), l2_normalize(txt_embs)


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
        hit_rows, hit_cols = np.where(matches)
        mrr += float((1.0 / (hit_cols + 1)).sum())
    return {
        "recall@1": round(r1 / n, 4),
        "recall@5": round(r5 / n, 4),
        "recall@10": round(r10 / n, 4),
        "mrr@10": round(mrr / n, 4),
    }


def compute_per_domain_metrics(img_embs: np.ndarray, txt_embs: np.ndarray, domains: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for dom in sorted(np.unique(domains)):
        mask = domains == dom
        if int(mask.sum()) < 5:
            continue
        m = compute_retrieval(txt_embs[mask], img_embs[mask])
        m["count"] = int(mask.sum())
        out[str(dom)] = m
    return out


def compute_cross_domain_roc_auc(img_embs: np.ndarray, txt_embs: np.ndarray, domains: np.ndarray, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    pos_scores = np.sum(img_embs * txt_embs, axis=1)
    neg_scores = []
    for i in range(len(img_embs)):
        diff_dom = np.flatnonzero(domains != domains[i])
        pool = diff_dom if len(diff_dom) > 0 else np.delete(np.arange(len(img_embs)), i)
        j = int(rng.choice(pool))
        neg_scores.append(float(np.dot(img_embs[i], txt_embs[j])))
    scores = np.concatenate([pos_scores, np.asarray(neg_scores, dtype=np.float32)])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    auc = (ranks[labels == 1].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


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


def main() -> None:
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    t0 = time.perf_counter()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPUs: {torch.cuda.device_count()}")

    rng = np.random.default_rng(SEED)
    input_root = Path("/kaggle/input")
    fashion_df = load_fashion_subset(input_root, FASHION_SAMPLE_MAX, rng)
    amazon_df = load_amazon_multidomain(input_root, AMAZON_PER_SPEC_TARGET, rng)
    catalog_df = pd.concat([fashion_df, amazon_df], ignore_index=True).drop_duplicates(subset=["id"]).reset_index(drop=True)
    catalog_df = create_stratified_splits(catalog_df, seed=SEED)

    train_df = catalog_df.loc[catalog_df["split"] == "train"].reset_index(drop=True)
    val_df = catalog_df.loc[catalog_df["split"] == "val"].reset_index(drop=True)
    test_df = catalog_df.loc[catalog_df["split"] == "test"].reset_index(drop=True)
    print(f"Multi-Domain Catalog: {len(catalog_df)} | train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print("Domain counts:", catalog_df["domain"].value_counts().to_dict())

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    h, w, mean, std = get_image_hw_norm(processor.image_processor)

    # Zero-shot evaluation on held-out multi-domain test set
    zs_img, zs_txt = encode_split(model, tokenizer, test_df, h, w, mean, std, device)
    zs_metrics = {
        "text_to_image": compute_retrieval(zs_txt, zs_img),
        "per_domain": compute_per_domain_metrics(zs_img, zs_txt, test_df["domain"].to_numpy()),
        "cross_domain_mismatch_roc_auc": compute_cross_domain_roc_auc(zs_img, zs_txt, test_df["domain"].to_numpy(), SEED),
    }
    print("Zero-Shot Multi-Domain:", json.dumps(zs_metrics, indent=2))

    # Contrastive Fine-Tuning
    trainable, total = configure_trainable_layers(model, UNFREEZE_TOP_LAYERS)
    print(f"Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)")

    train_ids = tokenizer(train_df["rich_text"].tolist(), padding="max_length", truncation=True, max_length=64, return_tensors="pt")["input_ids"]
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

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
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
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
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
                global_step += 1

        val_img, val_txt = encode_split(model, tokenizer, val_df, h, w, mean, std, device)
        val_t2i = compute_retrieval(val_txt, val_img)
        ep_info = {"epoch": epoch, "train_loss": round(loss_sum / max(1, steps_in_ep), 4), "val_text_to_image": val_t2i}
        history.append(ep_info)
        print(f"Epoch {epoch}/{EPOCHS}:", ep_info)

    # Final held-out test evaluation
    ft_img, ft_txt = encode_split(model, tokenizer, test_df, h, w, mean, std, device)
    ft_metrics = {
        "text_to_image": compute_retrieval(ft_txt, ft_img),
        "per_domain": compute_per_domain_metrics(ft_img, ft_txt, test_df["domain"].to_numpy()),
        "cross_domain_mismatch_roc_auc": compute_cross_domain_roc_auc(ft_img, ft_txt, test_df["domain"].to_numpy(), SEED),
    }
    report = {
        "model_name": MODEL_NAME,
        "experiment": "multidomain_siglip_contrastive",
        "catalog_size": int(len(catalog_df)),
        "test_size": int(len(test_df)),
        "domain_counts": {str(k): int(v) for k, v in catalog_df["domain"].value_counts().to_dict().items()},
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "zero_shot": zs_metrics,
        "finetuned": ft_metrics,
        "training_history": history,
    }
    OUT_METRICS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MULTIDOMAIN_METRICS_JSON=" + json.dumps(report))


if __name__ == "__main__":
    main()
