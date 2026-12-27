"""ShopSight Phase 3: Fast Contrastive Fine-Tuning of SigLIP (Kaggle GPU T4 x2).

Uses the exact same deterministic stratified split (SEED=42, VAL=0.10, TEST=0.10) as Phase 2
(run_baseline.py) so zero-shot vs fine-tuned comparisons are strictly apples-to-apples with
zero data leakage.

Throughput optimizations for Kaggle Tesla T4:
  - Dynamic fast PIL + NumPy preprocessing matching processor.image_processor (no per-sample
    Hugging Face BatchFeature overhead).
  - Pre-tokenized training text tensors stored once in RAM (padding="max_length", truncation=True).
  - DataLoader with num_workers=4, prefetch_factor=4, persistent_workers=True.
  - Selective unfreezing: top 3 vision & text encoder layers + final norms/heads + logit_scale/bias.
  - FP16 mixed precision + gradient accumulation (effective batch 128) + cosine LR + warmup.
  - Final evaluation directly on held-out test_df (4,445 items) to avoid wasting GPU time
    re-encoding the 35,529 train images after training.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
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
LOG_EVERY_STEPS = 100

SEED = 42
VAL_RATIO = 0.10
TEST_RATIO = 0.10
MIN_CLASS_COUNT = 5


def ensure_faiss():
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"])
            import faiss  # type: ignore

            return faiss
        except Exception as exc:
            print(f"Warning: faiss-cpu unavailable ({exc}); falling back to NumPy search.")
            return None


def clean_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def build_rich_text(row: pd.Series) -> str:
    title = clean_str(row.get("productDisplayName"))
    gender = clean_str(row.get("gender"))
    colour = clean_str(row.get("baseColour"))
    article_type = clean_str(row.get("articleType"))
    usage = clean_str(row.get("usage"))
    season = clean_str(row.get("season"))

    title_lower = title.lower()
    prefix_parts: list[str] = []
    for part in (gender, colour, article_type):
        if part and part.lower() not in title_lower and part.lower() not in {p.lower() for p in prefix_parts}:
            prefix_parts.append(part)

    suffix_parts: list[str] = []
    for part in (usage, season):
        if (
            part
            and part.lower() not in title_lower
            and part.lower() not in {p.lower() for p in prefix_parts}
            and part.lower() not in {p.lower() for p in suffix_parts}
        ):
            suffix_parts.append(part)

    head = " ".join(prefix_parts).strip()
    base = f"{head} {title}".strip() if head and title else (head or title)
    if suffix_parts:
        tags = ", ".join(suffix_parts)
        return f"{base} ({tags})" if base else tags
    return base


def locate_dataset() -> tuple[Path, Path]:
    input_root = Path("/kaggle/input")
    styles_matches = sorted(input_root.rglob("styles.csv"))
    if not styles_matches:
        raise FileNotFoundError(f"Could not find styles.csv under {input_root}")
    styles_path = min(styles_matches, key=lambda p: len(p.parts))
    dataset_dir = styles_path.parent
    images_dir = dataset_dir / "images"
    if not images_dir.exists():
        img_candidates = sorted(dataset_dir.rglob("images"))
        if not img_candidates:
            raise FileNotFoundError(f"Could not find images directory under {dataset_dir}")
        images_dir = img_candidates[0]
    return styles_path, images_dir


def load_catalog(styles_path: Path, images_dir: Path) -> pd.DataFrame:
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
    df["image_path"] = df["id"].map(lambda x: str(images_dir / f"{x}.jpg"))
    valid_text = (df["productDisplayName"] != "") | (df["articleType"] != "")
    df = df.loc[valid_text].copy()
    df["rich_text"] = df.apply(build_rich_text, axis=1)
    df = df.loc[df["rich_text"] != ""].reset_index(drop=True)
    return df


def create_stratified_splits(
    df: pd.DataFrame,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
    min_class_count: int = MIN_CLASS_COUNT,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    splits = np.full(len(out), "train", dtype=object)
    strat_col = out["articleType"].fillna("").astype(str)
    counts = strat_col.value_counts()

    for label, count in counts.items():
        if count < min_class_count or label == "":
            continue
        idxs = out.index[strat_col == label].to_numpy(copy=True)
        rng.shuffle(idxs)
        n_test = max(1, int(round(count * test_ratio)))
        n_val = max(1, int(round(count * val_ratio)))
        while n_test + n_val >= count:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        if n_test + n_val >= count:
            continue
        splits[idxs[:n_test]] = "test"
        splits[idxs[n_test : n_test + n_val]] = "val"

    out["split"] = splits
    return out


def build_mismatch_pairs(test_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = test_df.reset_index(drop=True)
    n = len(df)
    master_arr = df["masterCategory"].fillna("").astype(str).to_numpy()
    sub_arr = df["subCategory"].fillna("").astype(str).to_numpy()
    article_arr = df["articleType"].fillna("").astype(str).to_numpy()
    colour_arr = df["baseColour"].fillna("").astype(str).to_numpy()
    id_arr = df["id"].astype(str).to_numpy()

    by_master = {m: np.flatnonzero(master_arr == m) for m in np.unique(master_arr)}
    by_sub = {s: np.flatnonzero(sub_arr == s) for s in np.unique(sub_arr)}
    all_indices = np.arange(n)

    records: list[dict[str, object]] = []
    for i in range(n):
        records.append(
            {
                "img_pos": i,
                "txt_pos": i,
                "image_id": id_arr[i],
                "text_id": id_arr[i],
                "is_match": 1,
                "pair_type": "positive",
            }
        )
    for i in range(n):
        want_hard = (i % 2 == 0)
        chosen = -1
        pair_type = "easy_negative"
        if want_hard:
            candidates = [
                j
                for j in by_sub.get(sub_arr[i], np.array([], dtype=int))
                if j != i and (article_arr[j] != article_arr[i] or colour_arr[j] != colour_arr[i])
            ]
            if not candidates:
                candidates = [
                    j
                    for j in by_master.get(master_arr[i], np.array([], dtype=int))
                    if j != i and (article_arr[j] != article_arr[i] or colour_arr[j] != colour_arr[i])
                ]
            if candidates:
                chosen = int(rng.choice(candidates))
                pair_type = "hard_negative"
        if chosen == -1:
            easy_pool = np.flatnonzero(master_arr != master_arr[i])
            if len(easy_pool) > 0:
                chosen = int(rng.choice(easy_pool))
                pair_type = "easy_negative"
            else:
                chosen = int(rng.choice(all_indices[all_indices != i]))
                pair_type = "hard_negative"
        records.append(
            {
                "img_pos": i,
                "txt_pos": chosen,
                "image_id": id_arr[i],
                "text_id": id_arr[chosen],
                "is_match": 0,
                "pair_type": pair_type,
            }
        )
    return pd.DataFrame(records)


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), eps)


def compute_retrieval_metrics(
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
    batch_size: int = 512,
    mrr_k: int = 10,
) -> dict[str, float]:
    q = l2_normalize(query_embs)
    g = l2_normalize(gallery_embs)
    n = q.shape[0]
    max_k = min(max(max(ks), mrr_k), n)
    hit_counts = {k: 0 for k in ks}
    rr_sum = 0.0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = q[start:end] @ g.T
        if max_k < n:
            part = np.argpartition(-sims, max_k - 1, axis=1)[:, :max_k]
            row_idx = np.arange(end - start)[:, None]
            order = np.argsort(-sims[row_idx, part], axis=1)
            topk = part[row_idx, order]
        else:
            topk = np.argsort(-sims, axis=1)
        targets = np.arange(start, end)[:, None]
        matches = topk == targets
        for k in ks:
            hit_counts[k] += int(matches[:, : min(k, max_k)].any(axis=1).sum())
        mrr_matches = matches[:, : min(mrr_k, max_k)]
        has_hit = mrr_matches.any(axis=1)
        if has_hit.any():
            rr_sum += float(np.sum(1.0 / (np.argmax(mrr_matches[has_hit], axis=1) + 1)))
    res = {f"recall@{k}": round(hit_counts[k] / n, 6) for k in ks}
    res[f"mrr@{mrr_k}"] = round(rr_sum / n, 6)
    return res


def compute_visual_search_metrics(
    image_embs: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
    batch_size: int = 512,
) -> dict[str, float]:
    embs = l2_normalize(image_embs)
    n = embs.shape[0]
    max_k = min(max(ks), n - 1)
    hit_sums = {k: 0.0 for k in ks}
    prec_sums = {k: 0.0 for k in ks}
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = embs[start:end] @ embs.T
        for i in range(end - start):
            sims[i, start + i] = -np.inf
        part = np.argpartition(-sims, max_k - 1, axis=1)[:, :max_k]
        row_idx = np.arange(end - start)[:, None]
        order = np.argsort(-sims[row_idx, part], axis=1)
        topk = part[row_idx, order]
        same = labels[topk] == labels[start:end, None]
        for k in ks:
            rel_k = same[:, : min(k, max_k)]
            hit_sums[k] += float(rel_k.any(axis=1).sum())
            prec_sums[k] += float(rel_k.mean(axis=1).sum())
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"hit@{k}"] = round(hit_sums[k] / n, 6)
        metrics[f"precision@{k}"] = round(prec_sums[k] / n, 6)
    return metrics


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _average_precision_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    n_pos = int((labels == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(labels) + 1)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def compute_mismatch_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    roc_auc = _roc_auc_binary(s, y)
    pr_auc = _average_precision_binary(s, y)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    total_pos = int((y_sorted == 1).sum())
    total_neg = len(y_sorted) - total_pos
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    change_idx = np.flatnonzero(np.diff(s_sorted) != 0)
    eval_idx = np.append(change_idx, len(s_sorted) - 1)
    tp = tp_cum[eval_idx]
    fp = fp_cum[eval_idx]
    tn = total_neg - fp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(total_pos, 1)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    accuracy = (tp + tn) / len(y_sorted)
    best = int(np.argmax(f1))
    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "best_f1": round(float(f1[best]), 6),
        "best_threshold": round(float(s_sorted[eval_idx[best]]), 6),
        "accuracy_at_best_f1": round(float(accuracy[best]), 6),
        "precision_at_best_f1": round(float(precision[best]), 6),
        "recall_at_best_f1": round(float(recall[best]), 6),
    }


def extract_feature_tensor(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(output)}")


def autocast_ctx(device: torch.device):
    if device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return torch.cuda.amp.autocast(dtype=torch.float16)
    return nullcontext()


def extract_image_transform_config(image_processor) -> dict[str, object]:
    """Read exact resize/normalize specs from SigLIP's image_processor once at startup."""
    size = getattr(image_processor, "size", {"height": 224, "width": 224})
    if hasattr(size, "height") and hasattr(size, "width") and size.height and size.width:
        height = int(size.height)
        width = int(size.width)
    elif isinstance(size, dict) or hasattr(size, "get"):
        height = int(size.get("height", 224) or 224)
        width = int(size.get("width", 224) or 224)
    else:
        height = width = int(size)

    mean = np.asarray(getattr(image_processor, "image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(getattr(image_processor, "image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(1, 1, 3)
    resample_val = getattr(image_processor, "resample", Image.BICUBIC)
    try:
        resample = Image.Resampling(resample_val)
    except Exception:
        resample = resample_val if isinstance(resample_val, int) else Image.BICUBIC
    return {"height": height, "width": width, "mean": mean, "std": std, "resample": resample}


def fast_load_image_tensor(path: str, cfg: dict[str, object], hflip_aug: bool = False) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if hflip_aug and random.random() < 0.5:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgb = rgb.resize((cfg["width"], cfg["height"]), cfg["resample"])  # type: ignore[arg-type]
        arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - cfg["mean"]) / cfg["std"]  # type: ignore[operator]
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr))


def pretokenize_texts(processor, texts: list[str], chunk_size: int = 2048) -> dict[str, torch.Tensor]:
    """Tokenize all texts once with SigLIP's required padding='max_length'."""
    buckets: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(texts), chunk_size):
        batch = texts[start : start + chunk_size]
        enc = processor(
            text=batch,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        for k, v in enc.items():
            buckets.setdefault(k, []).append(v)
    return {k: torch.cat(vs, dim=0) for k, vs in buckets.items()}


def configure_selective_unfreezing(model, top_n: int = UNFREEZE_TOP_LAYERS) -> dict[str, int]:
    """Freeze base backbone; unfreeze top_n encoder layers, heads/norms, and logit params."""
    for param in model.parameters():
        param.requires_grad = False

    for branch_name in ("vision_model", "text_model"):
        branch = getattr(model, branch_name, None)
        if branch is None:
            continue
        encoder = getattr(branch, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if layers is not None:
            for layer in layers[-top_n:]:
                for param in layer.parameters():
                    param.requires_grad = True
        for attr in ("post_layernorm", "final_layer_norm", "head"):
            module = getattr(branch, attr, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True

    for attr in ("logit_scale", "logit_bias", "visual_projection", "text_projection"):
        obj = getattr(model, attr, None)
        if isinstance(obj, torch.nn.Parameter):
            obj.requires_grad = True
        elif isinstance(obj, torch.nn.Module):
            for param in obj.parameters():
                param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": int(trainable), "total_params": int(total)}


class FastImageIndexDataset(Dataset):
    def __init__(self, image_paths: list[str], img_cfg: dict[str, object], hflip_aug: bool = False):
        self.image_paths = image_paths
        self.img_cfg = img_cfg
        self.hflip_aug = hflip_aug

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return fast_load_image_tensor(self.image_paths[idx], self.img_cfg, self.hflip_aug), idx


@torch.no_grad()
def encode_images(
    model,
    image_paths: list[str],
    img_cfg: dict[str, object],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    loader_kwargs: dict[str, object] = {
        "batch_size": EVAL_IMAGE_BATCH,
        "shuffle": False,
        "num_workers": NUM_WORKERS,
        "pin_memory": (device.type == "cuda"),
    }
    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR
        loader_kwargs["persistent_workers"] = True

    loader = DataLoader(FastImageIndexDataset(image_paths, img_cfg, hflip_aug=False), **loader_kwargs)
    chunks = []
    for pv, _ in loader:
        pv = pv.to(device, non_blocking=True)
        with autocast_ctx(device):
            feats = extract_feature_tensor(model.get_image_features(pixel_values=pv))
        feats = F.normalize(feats.float(), dim=-1)
        chunks.append(feats.cpu().numpy())
    return np.vstack(chunks).astype(np.float32)


@torch.no_grad()
def encode_tokenized_texts(
    model,
    text_tensors: dict[str, torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    n = next(iter(text_tensors.values())).shape[0]
    chunks = []
    for start in range(0, n, EVAL_TEXT_BATCH):
        end = min(start + EVAL_TEXT_BATCH, n)
        inputs = {k: v[start:end].to(device, non_blocking=True) for k, v in text_tensors.items()}
        with autocast_ctx(device):
            feats = extract_feature_tensor(model.get_text_features(**inputs))
        feats = F.normalize(feats.float(), dim=-1)
        chunks.append(feats.cpu().numpy())
    return np.vstack(chunks).astype(np.float32)


def compute_contrastive_loss(model, pixel_values: torch.Tensor, text_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(pixel_values=pixel_values, **text_inputs, return_loss=True)
    loss = getattr(outputs, "loss", None)
    if loss is not None:
        return loss
    img_feats = F.normalize(extract_feature_tensor(model.get_image_features(pixel_values=pixel_values)).float(), dim=-1)
    txt_feats = F.normalize(extract_feature_tensor(model.get_text_features(**text_inputs)).float(), dim=-1)
    scale = getattr(model, "logit_scale", None)
    temp = scale.exp().clamp(max=100.0) if isinstance(scale, torch.nn.Parameter) else 14.0
    logits = (img_feats @ txt_feats.T) * temp
    targets = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def main() -> None:
    t0 = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True

    faiss = ensure_faiss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | CPU count: {os.cpu_count()} | workers: {NUM_WORKERS}", flush=True)

    gpu_info = []
    if device.type == "cuda":
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpu_info.append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / (1024**3), 2)})
            print(f"  GPU {i}: {p.name} ({gpu_info[-1]['vram_gb']} GB)", flush=True)

    styles_path, images_dir = locate_dataset()
    catalog = create_stratified_splits(load_catalog(styles_path, images_dir))
    split_counts = {str(k): int(v) for k, v in catalog["split"].value_counts().items()}
    print(f"Catalog cleaned: {len(catalog)} rows | splits: {split_counts}", flush=True)

    train_df = catalog.loc[catalog["split"] == "train"].reset_index(drop=True)
    val_df = catalog.loc[catalog["split"] == "val"].reset_index(drop=True)
    test_df = catalog.loc[catalog["split"] == "test"].reset_index(drop=True)

    from transformers import AutoModel, AutoProcessor

    print(f"Loading model: {MODEL_NAME}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    img_cfg = extract_image_transform_config(processor.image_processor)
    print(
        f"Fast image cfg: {img_cfg['width']}x{img_cfg['height']} | "
        f"mean={img_cfg['mean'].ravel().tolist()} | std={img_cfg['std'].ravel().tolist()}",  # type: ignore[union-attr]
        flush=True,
    )

    print("Pre-tokenizing train/val/test texts...", flush=True)
    t_tok = time.perf_counter()
    train_text_tensors = pretokenize_texts(processor, train_df["rich_text"].tolist())
    val_text_tensors = pretokenize_texts(processor, val_df["rich_text"].tolist())
    test_text_tensors = pretokenize_texts(processor, test_df["rich_text"].tolist())
    print(f"Pre-tokenization done in {time.perf_counter() - t_tok:.2f}s", flush=True)

    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    param_stats = configure_selective_unfreezing(model, UNFREEZE_TOP_LAYERS)
    pct = 100.0 * param_stats["trainable_params"] / max(param_stats["total_params"], 1)
    print(
        f"Selective unfreezing (top {UNFREEZE_TOP_LAYERS} layers): "
        f"{param_stats['trainable_params']:,} / {param_stats['total_params']:,} trainable ({pct:.2f}%)",
        flush=True,
    )

    # Zero-shot validation reference point (quick: only 4,445 val images)
    val_img_paths = val_df["image_path"].tolist()
    test_img_paths = test_df["image_path"].tolist()

    loader_kwargs: dict[str, object] = {
        "batch_size": BATCH_SIZE,
        "shuffle": True,
        "num_workers": NUM_WORKERS,
        "pin_memory": (device.type == "cuda"),
        "drop_last": True,
    }
    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        FastImageIndexDataset(train_df["image_path"].tolist(), img_cfg, hflip_aug=True),
        **loader_kwargs,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    total_opt_steps = max(1, (len(train_loader) * EPOCHS) // GRAD_ACCUM_STEPS)
    warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    )

    best_val_r1 = -1.0
    best_ckpt_dir = Path("best_siglip_model")
    history: list[dict[str, object]] = []
    skipped_nan = 0
    total_train_steps = len(train_loader)

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, (pixel_values, idxs) in enumerate(train_loader, start=1):
            pixel_values = pixel_values.to(device, non_blocking=True)
            text_inputs = {k: v[idxs].to(device, non_blocking=True) for k, v in train_text_tensors.items()}

            with autocast_ctx(device):
                raw_loss = compute_contrastive_loss(model, pixel_values, text_inputs)
                loss = raw_loss / GRAD_ACCUM_STEPS

            if not torch.isfinite(raw_loss):
                skipped_nan += 1
                optimizer.zero_grad(set_to_none=True)
                if skipped_nan <= 5:
                    print(f"Warning: skipped non-finite loss at epoch {epoch} step {step}", flush=True)
                continue

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())
            n_batches += 1

            if step % GRAD_ACCUM_STEPS == 0 or step == total_train_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], MAX_GRAD_NORM
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % LOG_EVERY_STEPS == 0 or step == total_train_steps:
                elapsed = time.perf_counter() - ep_t0
                avg_so_far = running_loss / max(n_batches, 1)
                print(
                    f"Epoch {epoch}/{EPOCHS} | Step {step}/{total_train_steps} | "
                    f"loss={avg_so_far:.4f} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

        avg_loss = round(running_loss / max(n_batches, 1), 5)
        val_img = encode_images(model, val_img_paths, img_cfg, device)
        val_txt = encode_tokenized_texts(model, val_text_tensors, device)
        val_t2i = compute_retrieval_metrics(val_txt, val_img)
        ep_sec = round(time.perf_counter() - ep_t0, 2)

        record = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "lr": round(float(scheduler.get_last_lr()[0]), 8),
            "val_text_to_image": val_t2i,
            "duration_sec": ep_sec,
        }
        history.append(record)
        print(
            f"[Epoch {epoch}/{EPOCHS} DONE] loss={avg_loss:.4f} | "
            f"val R@1={val_t2i['recall@1']:.4f} R@5={val_t2i['recall@5']:.4f} "
            f"R@10={val_t2i['recall@10']:.4f} MRR@10={val_t2i['mrr@10']:.4f} | {ep_sec}s",
            flush=True,
        )

        if val_t2i["recall@1"] > best_val_r1:
            best_val_r1 = val_t2i["recall@1"]
            best_ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_ckpt_dir)
            processor.save_pretrained(best_ckpt_dir)
            print(f"  -> Saved new best checkpoint to {best_ckpt_dir} (val R@1={best_val_r1:.4f})", flush=True)

    # Reload best checkpoint and evaluate strictly on held-out test_df (4,445 items)
    if best_ckpt_dir.exists():
        print(f"Reloading best checkpoint from {best_ckpt_dir}", flush=True)
        model = AutoModel.from_pretrained(best_ckpt_dir).to(device)
        model.eval()

    print(f"Evaluating best checkpoint on held-out test split ({len(test_df)} items)...", flush=True)
    test_img_embs = encode_images(model, test_img_paths, img_cfg, device)
    test_txt_embs = encode_tokenized_texts(model, test_text_tensors, device)

    t2i_metrics = compute_retrieval_metrics(test_txt_embs, test_img_embs)
    i2t_metrics = compute_retrieval_metrics(test_img_embs, test_txt_embs)
    vis_article = compute_visual_search_metrics(test_img_embs, test_df["articleType"].to_numpy())
    vis_subcat = compute_visual_search_metrics(test_img_embs, test_df["subCategory"].to_numpy())

    mismatch_pairs = build_mismatch_pairs(test_df, seed=SEED)
    pair_scores = np.sum(
        test_img_embs[mismatch_pairs["img_pos"].to_numpy()]
        * test_txt_embs[mismatch_pairs["txt_pos"].to_numpy()],
        axis=1,
    )
    pair_labels = mismatch_pairs["is_match"].to_numpy()
    pair_types = mismatch_pairs["pair_type"].to_numpy()

    mismatch_overall = compute_mismatch_metrics(pair_scores, pair_labels)
    mismatch_hard = compute_mismatch_metrics(
        pair_scores[pair_types != "easy_negative"], pair_labels[pair_types != "easy_negative"]
    )
    mismatch_easy = compute_mismatch_metrics(
        pair_scores[pair_types != "hard_negative"], pair_labels[pair_types != "hard_negative"]
    )
    mean_scores = {
        pt: round(float(pair_scores[pair_types == pt].mean()), 6)
        for pt in ("positive", "hard_negative", "easy_negative")
        if (pair_types == pt).any()
    }

    index_backend = "numpy"
    if faiss is not None:
        faiss_index = faiss.IndexFlatIP(test_img_embs.shape[1])
        faiss_index.add(np.ascontiguousarray(test_img_embs, dtype=np.float32))
        faiss.write_index(faiss_index, "shopsight_test_finetuned.index")
        index_backend = "faiss"

    out_dir = Path(".")
    np.save(out_dir / "test_image_embeddings_fp16.npy", test_img_embs.astype(np.float16))
    np.save(out_dir / "test_text_embeddings_fp16.npy", test_txt_embs.astype(np.float16))

    (out_dir / "training_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    finetuned_report = {
        "model_name": MODEL_NAME,
        "experiment": "contrastive_finetuned",
        "device": str(device),
        "gpus": gpu_info,
        "index_backend": index_backend,
        "catalog_size": int(len(catalog)),
        "eval_split_size": int(len(test_df)),
        "embedding_dim": int(test_img_embs.shape[1]),
        "split_counts": split_counts,
        "training_config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "unfreeze_top_layers": UNFREEZE_TOP_LAYERS,
            "skipped_nan_batches": skipped_nan,
            **param_stats,
        },
        "best_val_recall_at_1": round(best_val_r1, 6),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "text_to_image": t2i_metrics,
        "image_to_text": i2t_metrics,
        "visual_search_articleType": vis_article,
        "visual_search_subCategory": vis_subcat,
        "mismatch_detection": {
            "overall": mismatch_overall,
            "vs_hard_negative": mismatch_hard,
            "vs_easy_negative": mismatch_easy,
            "mean_cosine_by_type": mean_scores,
        },
    }
    (out_dir / "finetuned_metrics.json").write_text(
        json.dumps(finetuned_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== SHOPSIGHT FINE-TUNED SIGLIP RESULTS ===", flush=True)
    print(f"Text -> Image: {t2i_metrics}", flush=True)
    print(f"Image -> Text: {i2t_metrics}", flush=True)
    print(f"Visual Search (articleType): {vis_article}", flush=True)
    print(f"Mismatch Overall: {mismatch_overall}", flush=True)
    print(f"Mean Cosine by Pair Type: {mean_scores}", flush=True)
    print("FINETUNED_METRICS_JSON=" + json.dumps(finetuned_report, ensure_ascii=False), flush=True)
    print("TRAINING_HISTORY_JSON=" + json.dumps(history, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
