"""API integration tests for ShopSight FastAPI backend."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from api.server import app


class TestShopSightAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_and_catalog(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["catalog_size"], 20)

        cat = self.client.get("/api/catalog")
        self.assertEqual(cat.status_code, 200)
        self.assertGreaterEqual(len(cat.json()["items"]), 20)

    def test_metrics_endpoint_flags_preview_honestly(self) -> None:
        r = self.client.get("/api/metrics")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("is_preview", data)
        self.assertIn("baseline", data)
        self.assertIn("finetuned", data)

    def test_search_text_visual_hybrid_and_filters(self) -> None:
        # Turkish text search
        r_txt = self.client.post(
            "/api/search",
            json={"query_text": "lacivert erkek gömlek", "mode": "text", "top_k": 5},
        )
        self.assertEqual(r_txt.status_code, 200)
        res_txt = r_txt.json()["results"]
        self.assertEqual(res_txt[0]["id"], "SS-101")

        # Visual search using sample product
        r_vis = self.client.post(
            "/api/search",
            json={"sample_product_id": "SS-301", "mode": "visual", "top_k": 4},
        )
        self.assertEqual(r_vis.status_code, 200)
        self.assertEqual(r_vis.json()["results"][0]["id"], "SS-301")

        # Hybrid search + metadata filter
        r_hyb = self.client.post(
            "/api/search",
            json={
                "sample_product_id": "SS-101",
                "query_text": "kırmızı elbise",
                "mode": "hybrid",
                "alpha": 0.25,
                "masterCategory": "Apparel",
                "top_k": 3,
            },
        )
        self.assertEqual(r_hyb.status_code, 200)
        hyb_results = r_hyb.json()["results"]
        self.assertEqual(hyb_results[0]["id"], "SS-201")
        self.assertTrue(all(item["masterCategory"] == "Apparel" for item in hyb_results))

    def test_mismatch_match_vs_mismatch(self) -> None:
        r_match = self.client.post(
            "/api/mismatch",
            json={
                "sample_product_id": "SS-101",
                "seller_title": "Navy Blue Cotton Men Shirt",
                "seller_category": "Shirts",
                "seller_colour": "Navy",
            },
        )
        self.assertEqual(r_match.status_code, 200)
        self.assertEqual(r_match.json()["verdict"], "MATCH")
        self.assertGreater(r_match.json()["alignment_score"], 0.70)

        r_mis = self.client.post(
            "/api/mismatch",
            json={
                "sample_product_id": "SS-101",
                "seller_title": "Red Leather Women Running Shoes",
                "seller_category": "Sports Shoes",
                "seller_colour": "Red",
            },
        )
        self.assertEqual(r_mis.status_code, 200)
        self.assertEqual(r_mis.json()["verdict"], "MISMATCH")
        self.assertLess(r_mis.json()["alignment_score"], 0.55)


if __name__ == "__main__":
    unittest.main()
