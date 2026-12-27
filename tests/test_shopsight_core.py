"""Unit tests for ShopSight core modules (data, metrics, and VectorSearchEngine)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from shopsight.data import (
    build_mismatch_eval_pairs,
    build_rich_text,
    create_stratified_splits,
    load_fashion_catalog,
    unify_catalog_frames,
)
from shopsight.index import VectorSearchEngine
from shopsight.metrics import (
    compute_mismatch_metrics,
    compute_retrieval_metrics,
    compute_visual_search_metrics,
    l2_normalize,
)


class TestShopSightData(unittest.TestCase):
    def test_build_rich_text_deduplicates_and_skips_nan(self) -> None:
        row = {
            "gender": "Men",
            "baseColour": "Navy Blue",
            "articleType": "Shirts",
            "usage": "Casual",
            "season": float("nan"),
            "productDisplayName": "Men Navy Blue Casual Slim Shirt",
        }
        caption = build_rich_text(row)
        self.assertIn("Shirts", caption)
        self.assertIn("Men Navy Blue Casual Slim Shirt", caption)
        self.assertNotIn("nan", caption.lower())
        # Gender "Men" already appears in title, so shouldn't be duplicated at start
        self.assertEqual(caption.lower().count("men"), 1)

    def test_load_fashion_catalog_skips_malformed_and_missing_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "images"
            images_dir.mkdir()
            # Create JPG placeholders for id 101 and 103 only
            (images_dir / "101.jpg").write_bytes(b"fakejpg")
            (images_dir / "103.jpg").write_bytes(b"fakejpg")

            csv_path = root / "styles.csv"
            csv_path.write_text(
                "id,gender,masterCategory,subCategory,articleType,baseColour,season,usage,productDisplayName\n"
                "101,Men,Apparel,Topwear,Shirts,Blue,Summer,Casual,Blue Cotton Shirt\n"
                "102,Women,Footwear,Shoes,Heels,Red,Winter,Party,Red Heels\n"
                "103,Women,Accessories,Watches,Watches,Silver,Fall,Formal,Silver Analog Watch\n"
                "104,Men,Apparel,Topwear,Tshirts,Black,Summer,Casual,Extra,Comma,Broken\n",
                encoding="utf-8",
            )

            df = load_fashion_catalog(csv_path, images_dir)
            self.assertEqual(df["id"].tolist(), ["101", "103"])
            self.assertTrue(all(len(t) > 0 for t in df["rich_text"]))

    def test_create_stratified_splits_disjoint_and_rare_to_train(self) -> None:
        rows = []
        idx = 1
        for _ in range(20):
            rows.append({"id": str(idx), "articleType": "Tshirts"})
            idx += 1
        for _ in range(10):
            rows.append({"id": str(idx), "articleType": "Watches"})
            idx += 1
        for _ in range(2):
            rows.append({"id": str(idx), "articleType": "RareHat"})
            idx += 1
        df = pd.DataFrame(rows)

        s1 = create_stratified_splits(df, val_ratio=0.1, test_ratio=0.1, seed=42)
        s2 = create_stratified_splits(df, val_ratio=0.1, test_ratio=0.1, seed=42)
        self.assertEqual(s1["split"].tolist(), s2["split"].tolist())

        train_ids = set(s1.loc[s1["split"] == "train", "id"])
        val_ids = set(s1.loc[s1["split"] == "val", "id"])
        test_ids = set(s1.loc[s1["split"] == "test", "id"])
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))
        self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), len(df))

        # Rare class (<5 rows) must remain strictly in train
        rare_splits = set(s1.loc[s1["articleType"] == "RareHat", "split"])
        self.assertEqual(rare_splits, {"train"})

    def test_build_mismatch_eval_pairs_balanced_with_hard_and_easy(self) -> None:
        df = pd.DataFrame(
            [
                {"id": "1", "image_path": "1.jpg", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "rich_text": "Blue Shirt"},
                {"id": "2", "image_path": "2.jpg", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Tshirts", "baseColour": "Red", "rich_text": "Red Tshirt"},
                {"id": "3", "image_path": "3.jpg", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Sports Shoes", "baseColour": "Black", "rich_text": "Black Shoes"},
                {"id": "4", "image_path": "4.jpg", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Flip Flops", "baseColour": "White", "rich_text": "White Flip Flops"},
            ]
        )
        pairs = build_mismatch_eval_pairs(df, seed=42)
        self.assertEqual(len(pairs), 2 * len(df))
        self.assertEqual(int((pairs["is_match"] == 1).sum()), len(df))
        self.assertEqual(int((pairs["is_match"] == 0).sum()), len(df))
        self.assertIn("hard_negative", set(pairs["pair_type"]))
        self.assertIn("easy_negative", set(pairs["pair_type"]))

    def test_unify_catalog_frames_multidomain(self) -> None:
        fashion_df = pd.DataFrame(
            [
                {
                    "id": "101",
                    "productDisplayName": "Navy Cotton Shirt",
                    "masterCategory": "Apparel",
                    "subCategory": "Topwear",
                    "articleType": "Shirts",
                    "baseColour": "Navy Blue",
                    "gender": "Men",
                    "usage": "Casual",
                    "season": "Summer",
                    "image_path": "101.jpg",
                }
            ]
        )
        amazon_df = pd.DataFrame(
            [
                {
                    "id": "amz_1",
                    "domain": "Electronics",
                    "title": "Sony Wireless Headphones",
                    "masterCategory": "Electronics",
                    "subCategory": "Audio",
                    "articleType": "Headphones",
                    "baseColour": "Black",
                    "image_path": "amz_1.jpg",
                },
                {
                    "id": "amz_2",
                    "domain": "Home & Kitchen",
                    "title": "Electric Stainless Kettle",
                    "masterCategory": "Home & Kitchen",
                    "subCategory": "Kitchen Appliances",
                    "articleType": "Kitchen Appliances",
                    "baseColour": "Silver",
                    "image_path": "amz_2.jpg",
                },
                {
                    "id": "amz_3",
                    "domain": "Beauty & Care",
                    "title": "Vitamin C Face Serum",
                    "masterCategory": "Beauty & Care",
                    "subCategory": "Skincare",
                    "articleType": "Skincare",
                    "baseColour": "Orange",
                    "image_path": "amz_3.jpg",
                },
            ]
        )
        merged = unify_catalog_frames([fashion_df, amazon_df])
        self.assertEqual(len(merged), 4)
        self.assertEqual(
            set(merged["domain"]),
            {"Fashion", "Electronics", "Home & Kitchen", "Beauty & Care"},
        )
        self.assertEqual(merged.loc[merged["id"] == "amz_1", "gender"].iloc[0], "Unisex")
        self.assertTrue(all(merged["rich_text"].str.len() > 0))


class TestShopSightMetrics(unittest.TestCase):
    def test_retrieval_metrics_identity_is_perfect(self) -> None:
        rng = np.random.default_rng(7)
        embs = l2_normalize(rng.standard_normal((25, 16)))
        metrics = compute_retrieval_metrics(embs, embs, ks=(1, 5, 10), batch_size=8)
        self.assertEqual(metrics["recall@1"], 1.0)
        self.assertEqual(metrics["recall@5"], 1.0)
        self.assertEqual(metrics["recall@10"], 1.0)
        self.assertEqual(metrics["mrr@10"], 1.0)

    def test_visual_search_metrics_clustered(self) -> None:
        # 2 tightly separated clusters of 4 items each
        c0 = np.array([[1.0, 0.0], [0.99, 0.01], [0.98, 0.02], [0.97, -0.01]], dtype=np.float32)
        c1 = np.array([[0.0, 1.0], [0.01, 0.99], [-0.02, 0.98], [0.01, 0.97]], dtype=np.float32)
        embs = np.vstack([c0, c1])
        labels = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        metrics = compute_visual_search_metrics(embs, labels, ks=(1, 3))
        self.assertEqual(metrics["hit@1"], 1.0)
        self.assertEqual(metrics["precision@3"], 1.0)

    def test_mismatch_metrics_separable(self) -> None:
        scores = np.array([0.9, 0.85, 0.8, 0.75, 0.3, 0.2, 0.1, 0.05])
        labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        metrics = compute_mismatch_metrics(scores, labels)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["pr_auc"], 1.0)
        self.assertEqual(metrics["best_f1"], 1.0)
        self.assertEqual(metrics["accuracy_at_best_f1"], 1.0)


class TestVectorSearchEngine(unittest.TestCase):
    def test_build_search_filter_hybrid_and_roundtrip(self) -> None:
        embs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.4, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        meta = pd.DataFrame(
            [
                {"id": "1", "baseColour": "Blue", "articleType": "Shirts"},
                {"id": "2", "baseColour": "Red", "articleType": "Shirts"},
                {"id": "3", "baseColour": "Blue", "articleType": "Shoes"},
                {"id": "4", "baseColour": "Black", "articleType": "Watches"},
            ]
        )

        engine = VectorSearchEngine().build(embs, meta)
        res = engine.search(np.array([1.0, 0.0, 0.0]), top_k=2)
        self.assertEqual([r["id"] for r in res], ["1", "2"])

        filtered = engine.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=2,
            filters={"baseColour": "Red"},
        )
        self.assertEqual([r["id"] for r in filtered], ["2"])

        hybrid = engine.hybrid_search(
            image_emb=np.array([1.0, 0.0, 0.0]),
            text_emb=np.array([0.0, 1.0, 0.0]),
            alpha=0.2,
            top_k=2,
        )
        self.assertEqual(hybrid[0]["id"], "3")

        with tempfile.TemporaryDirectory() as tmp:
            engine.save(tmp)
            loaded = VectorSearchEngine.load(tmp)
            res2 = loaded.search(np.array([0.0, 0.0, 1.0]), top_k=1)
            self.assertEqual(res2[0]["id"], "4")


if __name__ == "__main__":
    unittest.main()
