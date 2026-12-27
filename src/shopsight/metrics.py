"""Pure-NumPy evaluation metrics for multimodal retrieval, visual search, and mismatch detection."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D or 2D array along the last axis in float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def compute_retrieval_metrics(
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
    batch_size: int = 512,
    mrr_k: int = 10,
) -> dict[str, float]:
    """Compute Recall@K and MRR@mrr_k assuming row i of query matches row i of gallery."""
    q = l2_normalize(query_embs)
    g = l2_normalize(gallery_embs)
    if q.shape[0] != g.shape[0]:
        raise ValueError(f"Query and gallery count must match, got {q.shape[0]} vs {g.shape[0]}.")
    n = q.shape[0]
    if n == 0:
        raise ValueError("Empty embedding array.")

    max_k = min(max(max(ks), mrr_k), n)
    hit_counts = {int(k): 0 for k in ks}
    rr_sum = 0.0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = q[start:end] @ g.T  # (B, N)
        # argpartition for fast top-k, then exact sort inside top-k
        if max_k < n:
            part = np.argpartition(-sims, max_k - 1, axis=1)[:, :max_k]
            row_idx = np.arange(end - start)[:, None]
            part_scores = sims[row_idx, part]
            order = np.argsort(-part_scores, axis=1)
            topk_indices = part[row_idx, order]
        else:
            topk_indices = np.argsort(-sims, axis=1)

        targets = np.arange(start, end)[:, None]
        matches = topk_indices == targets

        for k in ks:
            k_eff = min(int(k), max_k)
            hit_counts[int(k)] += int(matches[:, :k_eff].any(axis=1).sum())

        mrr_eff = min(mrr_k, max_k)
        mrr_matches = matches[:, :mrr_eff]
        has_hit = mrr_matches.any(axis=1)
        if has_hit.any():
            ranks = np.argmax(mrr_matches[has_hit], axis=1) + 1
            rr_sum += float(np.sum(1.0 / ranks))

    results: dict[str, float] = {f"recall@{int(k)}": round(hit_counts[int(k)] / n, 6) for k in ks}
    results[f"mrr@{mrr_k}"] = round(rr_sum / n, 6)
    return results


def compute_visual_search_metrics(
    image_embs: np.ndarray,
    labels: Sequence[object] | np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
    batch_size: int = 512,
) -> dict[str, float]:
    """Compute self-excluded Image-to-Image Hit@K and Precision@K for given category labels."""
    embs = l2_normalize(image_embs)
    lbl = np.asarray(labels)
    n = embs.shape[0]
    if n != len(lbl):
        raise ValueError(f"Embeddings and labels length mismatch: {n} vs {len(lbl)}.")
    if n < 2:
        raise ValueError("Need at least 2 samples for self-excluded visual search metrics.")

    max_k = min(max(ks), n - 1)
    hit_sums = {int(k): 0.0 for k in ks}
    prec_sums = {int(k): 0.0 for k in ks}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = embs[start:end] @ embs.T  # (B, N)
        # Mask self-match
        for i in range(end - start):
            sims[i, start + i] = -np.inf

        if max_k < n:
            part = np.argpartition(-sims, max_k - 1, axis=1)[:, :max_k]
            row_idx = np.arange(end - start)[:, None]
            part_scores = sims[row_idx, part]
            order = np.argsort(-part_scores, axis=1)
            topk_indices = part[row_idx, order]
        else:
            topk_indices = np.argsort(-sims, axis=1)[:, :max_k]

        query_labels = lbl[start:end, None]
        neighbor_labels = lbl[topk_indices]
        same = neighbor_labels == query_labels

        for k in ks:
            k_eff = min(int(k), max_k)
            rel_k = same[:, :k_eff]
            hit_sums[int(k)] += float(rel_k.any(axis=1).sum())
            prec_sums[int(k)] += float(rel_k.mean(axis=1).sum())

    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"hit@{int(k)}"] = round(hit_sums[int(k)] / n, 6)
        metrics[f"precision@{int(k)}"] = round(prec_sums[int(k)] / n, 6)
    return metrics


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Exact Mann-Whitney U statistic with average ranks for ties
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)

    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    sum_pos_ranks = float(ranks[pos].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _average_precision_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    n_pos = int((labels == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    ranks = np.arange(1, len(labels) + 1)
    precisions = tp / ranks
    return float(np.sum(precisions[sorted_labels == 1]) / n_pos)


def compute_mismatch_metrics(scores: np.ndarray, labels: Sequence[int] | np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, and optimal F1 threshold metrics for binary match prediction."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(s) != len(y) or len(s) == 0:
        raise ValueError("scores and labels must have the same non-zero length.")

    roc_auc = _roc_auc_binary(s, y)
    pr_auc = _average_precision_binary(s, y)

    # Search optimal F1 across sorted thresholds
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    total_pos = int((y_sorted == 1).sum())
    total_neg = len(y_sorted) - total_pos
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)

    # Evaluate only at threshold change points (avoid splitting ties)
    change_idx = np.flatnonzero(np.diff(s_sorted) != 0)
    eval_idx = np.append(change_idx, len(s_sorted) - 1)

    tp = tp_cum[eval_idx]
    fp = fp_cum[eval_idx]
    fn = total_pos - tp
    tn = total_neg - fp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(total_pos, 1)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    accuracy = (tp + tn) / len(y_sorted)

    best_pos = int(np.argmax(f1))
    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "best_f1": round(float(f1[best_pos]), 6),
        "best_threshold": round(float(s_sorted[eval_idx[best_pos]]), 6),
        "accuracy_at_best_f1": round(float(accuracy[best_pos]), 6),
        "precision_at_best_f1": round(float(precision[best_pos]), 6),
        "recall_at_best_f1": round(float(recall[best_pos]), 6),
    }
