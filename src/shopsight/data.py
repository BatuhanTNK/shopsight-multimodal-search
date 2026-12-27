"""Catalog loading, rich text synthesis, deterministic splits, and mismatch pair generation."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


def _clean_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def build_rich_text(row: Mapping[str, object]) -> str:
    """Build a concise, deduplicated English catalog caption from product attributes."""
    title = _clean_str(row.get("productDisplayName"))
    gender = _clean_str(row.get("gender"))
    colour = _clean_str(row.get("baseColour"))
    article_type = _clean_str(row.get("articleType"))
    usage = _clean_str(row.get("usage"))
    season = _clean_str(row.get("season"))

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
    main = title.strip()
    base = f"{head} {main}".strip() if head and main else (head or main)

    if suffix_parts:
        tags = ", ".join(suffix_parts)
        return f"{base} ({tags})" if base else tags
    return base


def load_fashion_catalog(styles_csv_path: str | Path, images_dir: str | Path) -> pd.DataFrame:
    """Load and clean the Fashion Product Images catalog, filtering to existing JPG files."""
    styles_path = Path(styles_csv_path)
    img_dir = Path(images_dir)

    df = pd.read_csv(styles_path, on_bad_lines="skip")
    if "id" not in df.columns:
        raise ValueError(f"Expected 'id' column in {styles_path}, found {list(df.columns)}")

    df = df.copy()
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
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].map(_clean_str)

    image_paths = df["id"].map(lambda item_id: img_dir / f"{item_id}.jpg")
    df["image_path"] = image_paths.map(str)
    exists_mask = image_paths.map(Path.exists)
    df = df.loc[exists_mask].copy()

    # Keep rows with at least a product title or article type
    valid_text_mask = (df["productDisplayName"] != "") | (df["articleType"] != "")
    df = df.loc[valid_text_mask].copy()

    df["rich_text"] = df.apply(build_rich_text, axis=1)
    df = df.loc[df["rich_text"] != ""].reset_index(drop=True)
    return df


UNIFIED_CATALOG_COLUMNS = [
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


def unify_catalog_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Normalize and merge heterogeneous e-commerce DataFrames into a unified multi-domain schema.

    Preserves backward compatibility with Fashion catalogs (defaults missing `domain` to
    `"Fashion"` and `gender` to `"Unisex"`), deduplicates by string `id`, synthesizes
    `rich_text` when missing, and guarantees a consistent column set across domains
    (Fashion, Electronics, Home & Kitchen, Beauty & Care).
    """
    normalized: list[pd.DataFrame] = []
    for frame in frames:
        if frame is None or frame.empty:
            continue
        df = frame.copy()
        if "id" not in df.columns:
            raise ValueError("Each catalog DataFrame must contain an 'id' column.")
        df["id"] = df["id"].astype(str).str.strip()

        if "productDisplayName" not in df.columns and "title" in df.columns:
            df["productDisplayName"] = df["title"].map(_clean_str)
        elif "productDisplayName" not in df.columns:
            df["productDisplayName"] = ""
        else:
            df["productDisplayName"] = df["productDisplayName"].map(_clean_str)

        defaults = {
            "domain": "Fashion",
            "masterCategory": "General",
            "subCategory": "General",
            "articleType": "Other",
            "baseColour": "Unknown",
            "gender": "Unisex",
            "usage": "General",
            "season": "All Season",
            "image_path": "",
        }
        for col, default_val in defaults.items():
            if col not in df.columns:
                df[col] = default_val
            else:
                df[col] = df[col].map(_clean_str).replace("", default_val)

        if "rich_text" not in df.columns:
            df["rich_text"] = df.apply(build_rich_text, axis=1)
        else:
            missing_mask = df["rich_text"].map(_clean_str) == ""
            df["rich_text"] = df["rich_text"].map(_clean_str)
            if bool(missing_mask.any()):
                df.loc[missing_mask, "rich_text"] = df.loc[missing_mask].apply(build_rich_text, axis=1)

        df = df.loc[(df["id"] != "") & (df["rich_text"] != "")].copy()
        normalized.append(df[UNIFIED_CATALOG_COLUMNS])

    if not normalized:
        return pd.DataFrame(columns=UNIFIED_CATALOG_COLUMNS)

    merged = pd.concat(normalized, ignore_index=True)
    merged = merged.drop_duplicates(subset=["id"]).reset_index(drop=True)
    return merged


def create_stratified_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    min_class_count: int = 5,
) -> pd.DataFrame:
    """Assign deterministic train/val/test splits stratified by articleType."""
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and val_ratio + test_ratio < 0.9):
        raise ValueError("val_ratio and test_ratio must be positive and leave room for train.")

    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    splits = np.full(len(out), "train", dtype=object)

    strat_col = out["articleType"].fillna("").astype(str)
    counts = strat_col.value_counts()

    for label, count in counts.items():
        idxs = out.index[strat_col == label].to_numpy(copy=True)
        if count < min_class_count or label == "":
            # Route rare classes strictly to train so stratification stays stable
            continue
        rng.shuffle(idxs)
        n_test = max(1, int(round(count * test_ratio)))
        n_val = max(1, int(round(count * val_ratio)))
        # Ensure at least 1 sample remains in train
        while n_test + n_val >= count:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        if n_test + n_val >= count:
            continue
        test_idxs = idxs[:n_test]
        val_idxs = idxs[n_test : n_test + n_val]
        splits[test_idxs] = "test"
        splits[val_idxs] = "val"

    out["split"] = splits
    return out


def build_mismatch_eval_pairs(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create balanced 50/50 positive vs negative (hard + easy) image-text mismatch pairs."""
    rng = np.random.default_rng(seed)
    df = test_df.reset_index(drop=True)
    n = len(df)
    if n < 2:
        raise ValueError("Need at least 2 rows in test_df to build mismatch evaluation pairs.")

    records: list[dict[str, object]] = []
    # Positive pairs (100% of test rows)
    for row in df.itertuples(index=False):
        records.append(
            {
                "image_id": str(row.id),
                "image_path": str(row.image_path),
                "text_id": str(row.id),
                "text": str(row.rich_text),
                "is_match": 1,
                "pair_type": "positive",
            }
        )

    master_arr = df["masterCategory"].fillna("").astype(str).to_numpy()
    sub_arr = df["subCategory"].fillna("").astype(str).to_numpy()
    article_arr = df["articleType"].fillna("").astype(str).to_numpy()
    colour_arr = df["baseColour"].fillna("").astype(str).to_numpy()
    id_arr = df["id"].astype(str).to_numpy()
    path_arr = df["image_path"].astype(str).to_numpy()
    text_arr = df["rich_text"].astype(str).to_numpy()

    by_master: dict[str, np.ndarray] = {}
    for m in np.unique(master_arr):
        by_master[m] = np.flatnonzero(master_arr == m)

    by_sub: dict[str, np.ndarray] = {}
    for s in np.unique(sub_arr):
        by_sub[s] = np.flatnonzero(sub_arr == s)

    all_indices = np.arange(n)

    for i in range(n):
        want_hard = (i % 2 == 0)
        chosen_idx = -1
        pair_type = "easy_negative"

        if want_hard:
            # Prefer same subCategory with different articleType or colour
            sub_pool = by_sub.get(sub_arr[i], np.array([], dtype=int))
            candidates = [
                j
                for j in sub_pool
                if j != i and (article_arr[j] != article_arr[i] or colour_arr[j] != colour_arr[i])
            ]
            if not candidates:
                master_pool = by_master.get(master_arr[i], np.array([], dtype=int))
                candidates = [
                    j
                    for j in master_pool
                    if j != i and (article_arr[j] != article_arr[i] or colour_arr[j] != colour_arr[i])
                ]
            if candidates:
                chosen_idx = int(rng.choice(candidates))
                pair_type = "hard_negative"

        if chosen_idx == -1:
            easy_pool = np.flatnonzero(master_arr != master_arr[i])
            if len(easy_pool) > 0:
                chosen_idx = int(rng.choice(easy_pool))
                pair_type = "easy_negative"
            else:
                fallback = all_indices[all_indices != i]
                chosen_idx = int(rng.choice(fallback))
                pair_type = "hard_negative"

        records.append(
            {
                "image_id": str(id_arr[i]),
                "image_path": str(path_arr[i]),
                "text_id": str(id_arr[chosen_idx]),
                "text": str(text_arr[chosen_idx]),
                "is_match": 0,
                "pair_type": pair_type,
            }
        )

    pairs_df = pd.DataFrame(records)
    return pairs_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
