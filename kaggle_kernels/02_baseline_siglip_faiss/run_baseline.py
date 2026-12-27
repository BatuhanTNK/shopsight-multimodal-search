"""ShopSight Phase 2: Standalone Zero-Shot SigLIP + FAISS Baseline Benchmark for Kaggle GPU.

Evaluates google/siglip-base-patch16-224 zero-shot on the stratified test split of
paramaggarwal/fashion-product-images-small:
  - Text-to-Image retrieval (Recall@1, Recall@5, Recall@10, MRR@10)
  - Image-to-Text retrieval (Recall@1, Recall@5, Recall@10, MRR@10)
  - Image-to-Image visual search on articleType & subCategory (Hit@K, Precision@K)
  - Image-Text mismatch detection (positive / hard negative / easy negative)

Exports compact FP16 embeddings, deterministic catalog_splits.csv, optional FAISS index,
baseline_metrics.json, and sample_queries.json to /kaggle/working/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MODEL_NAME = "google/siglip-base-patch16-224"
IMAGE_BATCH_SIZE = 128
TEXT_BATCH_SIZE = 256
NUM_WORKERS = 2
SEED = 42
VAL_RATIO = 0.10
TEST_RATIO = 0.10
MIN_CLASS_COUNT = 5


def ensure_faiss():
    """Import faiss if available, otherwise attempt a quiet CPU install."""
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError:
        print("faiss not found; attempting pip install faiss-cpu...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"]
            )
            import faiss  # type: ignore

            return faiss
        except Exception as exc:
            print(f"Warning: faiss-cpu unavailable ({exc}); falling back to NumPy search.")
            return None


def clean_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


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
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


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
    """Handle both Tensor and BaseModelOutputWithPooling across transformers versions."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(output)}")


class ProductImageDataset(Dataset):
    def __init__(self, image_paths: list[str], processor):
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.image_paths[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            inputs = self.processor(images=rgb, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)


def autocast_ctx(device: torch.device):
    if device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return torch.cuda.amp.autocast(dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def encode_images(model, processor, image_paths: list[str], device: torch.device) -> np.ndarray:
    dataset = ProductImageDataset(image_paths, processor)
    loader = DataLoader(
        dataset,
        batch_size=IMAGE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    chunks: list[np.ndarray] = []
    total = len(dataset)
    done = 0
    for pixel_values in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        with autocast_ctx(device):
            feats = extract_feature_tensor(model.get_image_features(pixel_values=pixel_values))
        feats = feats.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        chunks.append(feats.cpu().numpy())
        done += len(pixel_values)
        if done % (IMAGE_BATCH_SIZE * 25) == 0 or done == total:
            print(f"  Images encoded: {done}/{total}")
    return np.vstack(chunks).astype(np.float32)


@torch.no_grad()
def encode_texts(model, processor, texts: list[str], device: torch.device) -> np.ndarray:
    chunks: list[np.ndarray] = []
    total = len(texts)
    for start in range(0, total, TEXT_BATCH_SIZE):
        batch = texts[start : start + TEXT_BATCH_SIZE]
        # SigLIP expects padding="max_length" (64 tokens)
        inputs = processor(
            text=batch,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        with autocast_ctx(device):
            feats = extract_feature_tensor(model.get_text_features(**inputs))
        feats = feats.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        chunks.append(feats.cpu().numpy())
        done = min(start + TEXT_BATCH_SIZE, total)
        if done % (TEXT_BATCH_SIZE * 25) == 0 or done == total:
            print(f"  Texts encoded: {done}/{total}")
    return np.vstack(chunks).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    faiss = ensure_faiss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | CPU count: {os.cpu_count()}")
    gpu_info = []
    if device.type == "cuda":
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpu_info.append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / (1024**3), 2)})
            print(f"  GPU {i}: {p.name} ({gpu_info[-1]['vram_gb']} GB)")

    styles_path, images_dir = locate_dataset()
    print(f"Dataset styles.csv: {styles_path} | images: {images_dir}")
    catalog = load_catalog(styles_path, images_dir)
    catalog = create_stratified_splits(catalog)
    split_counts = {str(k): int(v) for k, v in catalog["split"].value_counts().items()}
    print(f"Catalog cleaned: {len(catalog)} rows | splits: {split_counts}")

    from transformers import AutoModel, AutoProcessor

    print(f"Loading model: {MODEL_NAME}")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    t_img = time.perf_counter()
    print("Encoding catalog images...")
    img_embs = encode_images(model, processor, catalog["image_path"].tolist(), device)
    img_sec = round(time.perf_counter() - t_img, 2)

    t_txt = time.perf_counter()
    print("Encoding catalog texts...")
    txt_embs = encode_texts(model, processor, catalog["rich_text"].tolist(), device)
    txt_sec = round(time.perf_counter() - t_txt, 2)

    # Evaluate strictly on test split
    test_mask = (catalog["split"] == "test").to_numpy()
    test_df = catalog.loc[test_mask].reset_index(drop=True)
    test_img_embs = img_embs[test_mask]
    test_txt_embs = txt_embs[test_mask]
    print(f"Evaluating on test split: {len(test_df)} items")

    t2i_metrics = compute_retrieval_metrics(test_txt_embs, test_img_embs)
    i2t_metrics = compute_retrieval_metrics(test_img_embs, test_txt_embs)
    vis_article = compute_visual_search_metrics(test_img_embs, test_df["articleType"].to_numpy())
    vis_subcat = compute_visual_search_metrics(test_img_embs, test_df["subCategory"].to_numpy())

    mismatch_pairs = build_mismatch_pairs(test_df, seed=SEED)
    img_pos = mismatch_pairs["img_pos"].to_numpy()
    txt_pos = mismatch_pairs["txt_pos"].to_numpy()
    pair_scores = np.sum(test_img_embs[img_pos] * test_txt_embs[txt_pos], axis=1)
    pair_labels = mismatch_pairs["is_match"].to_numpy()
    pair_types = mismatch_pairs["pair_type"].to_numpy()

    mismatch_overall = compute_mismatch_metrics(pair_scores, pair_labels)
    hard_mask = pair_types != "easy_negative"
    easy_mask = pair_types != "hard_negative"
    mismatch_hard = compute_mismatch_metrics(pair_scores[hard_mask], pair_labels[hard_mask])
    mismatch_easy = compute_mismatch_metrics(pair_scores[easy_mask], pair_labels[easy_mask])
    mean_scores = {
        pt: round(float(pair_scores[pair_types == pt].mean()), 6)
        for pt in ("positive", "hard_negative", "easy_negative")
        if (pair_types == pt).any()
    }

    # Build FAISS index over full catalog image embeddings
    t_idx = time.perf_counter()
    faiss_index = None
    index_backend = "numpy"
    if faiss is not None:
        faiss_index = faiss.IndexFlatIP(img_embs.shape[1])
        faiss_index.add(np.ascontiguousarray(img_embs, dtype=np.float32))
        index_backend = "faiss"
    idx_sec = round(time.perf_counter() - t_idx, 3)

    # Sample queries for portfolio showcase
    sample_text_queries = [
        "navy blue casual men shirt",
        "black running sports shoes",
        "red women dress",
        "silver analog wrist watch",
        "blue denim jeans",
    ]
    sample_q_embs = encode_texts(model, processor, sample_text_queries, device)

    def top_items(q_vec: np.ndarray, k: int = 5, exclude_idx: int | None = None) -> list[dict]:
        q_2d = np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32)
        ask_k = k + (1 if exclude_idx is not None else 0)
        if faiss_index is not None:
            sc, idxs = faiss_index.search(q_2d, ask_k)
            score_row, idx_row = sc[0], idxs[0]
        else:
            sims = (q_2d @ img_embs.T)[0]
            idx_row = np.argsort(-sims)[:ask_k]
            score_row = sims[idx_row]
        out = []
        for idx, score in zip(idx_row, score_row):
            if exclude_idx is not None and int(idx) == exclude_idx:
                continue
            r = catalog.iloc[int(idx)]
            out.append(
                {
                    "id": str(r["id"]),
                    "title": str(r["productDisplayName"]),
                    "articleType": str(r["articleType"]),
                    "baseColour": str(r["baseColour"]),
                    "score": round(float(score), 4),
                }
            )
            if len(out) >= k:
                break
        return out

    sample_queries_report = {
        "text_to_image": [
            {"query": q, "top_5": top_items(sample_q_embs[i], k=5)}
            for i, q in enumerate(sample_text_queries)
        ],
        "visual_search": [],
        "mismatch_examples": [],
    }
    for pos in (0, len(catalog) // 3, (2 * len(catalog)) // 3):
        r = catalog.iloc[pos]
        sample_queries_report["visual_search"].append(
            {
                "query_id": str(r["id"]),
                "query_title": str(r["productDisplayName"]),
                "top_5_neighbors": top_items(img_embs[pos], k=5, exclude_idx=pos),
            }
        )
    for pt in ("positive", "hard_negative", "easy_negative"):
        matches = np.flatnonzero(pair_types == pt)
        if len(matches) > 0:
            m = int(matches[0])
            row = mismatch_pairs.iloc[m]
            sample_queries_report["mismatch_examples"].append(
                {
                    "pair_type": pt,
                    "is_match": int(row["is_match"]),
                    "image_title": str(test_df.iloc[int(row["img_pos"])]["productDisplayName"]),
                    "text_caption": str(test_df.iloc[int(row["txt_pos"])]["rich_text"]),
                    "cosine_similarity": round(float(pair_scores[m]), 4),
                }
            )

    # Save artifacts
    out_dir = Path(".")
    catalog_to_save = catalog.drop(columns=["image_path"])
    catalog_to_save.to_csv(out_dir / "catalog_splits.csv", index=False)
    np.save(out_dir / "image_embeddings_fp16.npy", img_embs.astype(np.float16))
    np.save(out_dir / "text_embeddings_fp16.npy", txt_embs.astype(np.float16))
    if faiss_index is not None:
        faiss.write_index(faiss_index, str(out_dir / "shopsight_image.index"))

    metrics_report = {
        "model_name": MODEL_NAME,
        "experiment": "zero_shot_baseline",
        "device": str(device),
        "gpus": gpu_info,
        "index_backend": index_backend,
        "catalog_size": int(len(catalog)),
        "embedding_dim": int(img_embs.shape[1]),
        "split_counts": split_counts,
        "timings_sec": {
            "encode_images": img_sec,
            "encode_texts": txt_sec,
            "build_index": idx_sec,
            "total": round(time.perf_counter() - t0, 2),
        },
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

    (out_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "sample_queries.json").write_text(
        json.dumps(sample_queries_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== SHOPSIGHT ZERO-SHOT SIGLIP BASELINE RESULTS ===")
    print(f"Text -> Image: {t2i_metrics}")
    print(f"Image -> Text: {i2t_metrics}")
    print(f"Visual Search (articleType): {vis_article}")
    print(f"Mismatch Overall: {mismatch_overall}")
    print(f"Mean Cosine by Pair Type: {mean_scores}")
    print(f"Total Runtime: {metrics_report['timings_sec']['total']} s | Index: {index_backend}")


if __name__ == "__main__":
    main()
