"""API integration tests for ShopSight FastAPI backend backed by the 240-SKU real Kaggle catalog."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from api.server import app


class TestShopSightAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.catalog = cls.client.get("/api/catalog").json()["items"]

    def test_health_and_catalog(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["catalog_size"], 100)
        self.assertEqual(body["mode"], "real_kaggle_catalog")

        self.assertEqual(len(self.catalog), body["catalog_size"])
        self.assertTrue(all(str(i["image_url"]).startswith("./catalog/images/") for i in self.catalog))
        # Confirm first 12 products span 12 distinct fashion categories
        self.assertEqual(len({i["articleType"] for i in self.catalog[:12]}), 12)

    def test_metrics_endpoint_has_verified_kaggle_reports(self) -> None:
        r = self.client.get("/api/metrics")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertFalse(data["is_preview"])
        self.assertIsNotNone(data["baseline"])
        self.assertIsNotNone(data["finetuned"])

    def test_search_text_visual_hybrid_and_filters(self) -> None:
        # Turkish text search for navy shirt
        r_txt = self.client.post(
            "/api/search",
            json={"query_text": "lacivert erkek gömlek", "mode": "text", "top_k": 5},
        )
        self.assertEqual(r_txt.status_code, 200)
        res_txt = r_txt.json()["results"]
        self.assertEqual(res_txt[0]["articleType"], "Shirts")

        # Visual search using a real Sports Shoes item
        shoe = next(x for x in self.catalog if x["articleType"] == "Sports Shoes")
        r_vis = self.client.post(
            "/api/search",
            json={"sample_product_id": shoe["id"], "mode": "visual", "top_k": 4},
        )
        self.assertEqual(r_vis.status_code, 200)
        self.assertEqual(r_vis.json()["results"][0]["id"], shoe["id"])

        # Hybrid search + metadata filter
        shirt = next(x for x in self.catalog if x["articleType"] == "Shirts")
        r_hyb = self.client.post(
            "/api/search",
            json={
                "sample_product_id": shirt["id"],
                "query_text": "kırmızı elbise",
                "mode": "hybrid",
                "alpha": 0.2,
                "masterCategory": "Apparel",
                "top_k": 4,
            },
        )
        self.assertEqual(r_hyb.status_code, 200)
        hyb_results = r_hyb.json()["results"]
        self.assertGreaterEqual(len(hyb_results), 1)
        self.assertTrue(all(item["masterCategory"] == "Apparel" for item in hyb_results))

    def test_mismatch_match_vs_mismatch(self) -> None:
        shirt = next(x for x in self.catalog if x["articleType"] == "Shirts")
        shoe = next(
            x for x in self.catalog
            if x["masterCategory"] != shirt["masterCategory"]
            and x["baseColour"].lower() != shirt["baseColour"].lower()
        )

        r_match = self.client.post(
            "/api/mismatch",
            json={
                "sample_product_id": shirt["id"],
                "seller_title": shirt["title"],
                "seller_category": shirt["articleType"],
                "seller_colour": shirt["baseColour"],
            },
        )
        self.assertEqual(r_match.status_code, 200)
        self.assertEqual(r_match.json()["verdict"], "MATCH")
        self.assertGreater(r_match.json()["alignment_score"], 0.68)

        r_mis = self.client.post(
            "/api/mismatch",
            json={
                "sample_product_id": shirt["id"],
                "seller_title": shoe["title"],
                "seller_category": shoe["articleType"],
                "seller_colour": shoe["baseColour"],
            },
        )
        self.assertEqual(r_mis.status_code, 200)
        self.assertEqual(r_mis.json()["verdict"], "MISMATCH")
        self.assertLess(r_mis.json()["alignment_score"], 0.55)


if __name__ == "__main__":
    unittest.main()
