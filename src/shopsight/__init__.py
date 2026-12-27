"""ShopSight: Multimodal E-Commerce Visual Search & Mismatch Detection."""

from shopsight.data import (
    build_mismatch_eval_pairs,
    build_rich_text,
    create_stratified_splits,
    load_fashion_catalog,
)
from shopsight.index import VectorSearchEngine
from shopsight.metrics import (
    compute_mismatch_metrics,
    compute_retrieval_metrics,
    compute_visual_search_metrics,
    l2_normalize,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "build_mismatch_eval_pairs",
    "build_rich_text",
    "compute_mismatch_metrics",
    "compute_retrieval_metrics",
    "compute_visual_search_metrics",
    "create_stratified_splits",
    "l2_normalize",
    "load_fashion_catalog",
    "VectorSearchEngine",
]
