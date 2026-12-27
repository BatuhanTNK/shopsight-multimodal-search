"""API integration tests for ShopSight FastAPI backend backed by the multi-domain HD catalog."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from api.server import PUBLIC_CATALOG_DIR, app

EXPECTED_DOMAINS = {"Fashion", "Electronics", "Home & Kitchen", "Beauty & Care"}


class TestShopSightAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.catalog_resp = cls.client.get("/api/catalog").json()
        cls.catalog = cls.catalog_resp["items"]

    def test_health_and_multidomain_catalog(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["catalog_size"], 220)
        self.assertEqual(body["mode"], "real_kaggle_catalog")

        self.assertEqual(len(self.catalog), body["catalog_size"])
        self.assertGreaterEqual(sum(1 for x in self.catalog if x["articleType"] == "Wallets"), 10)
        self.assertTrue(all(str(i["image_url"]).startswith("./catalog/images/") for i in self.catalog))

        # Verify all 4 domains exist and are exposed in filters
        domains = {i.get("domain") for i in self.catalog}
        self.assertEqual(domains, EXPECTED_DOMAINS)
        self.assertEqual(set(self.catalog_resp["filters"]["domains"]), EXPECTED_DOMAINS)

        # Verify opening grid spans all 4 domains immediately and >=10 distinct articleTypes in first 12
        self.assertEqual({i["domain"] for i in self.catalog[:4]}, EXPECTED_DOMAINS)
        self.assertEqual({i["domain"] for i in self.catalog[:12]}, EXPECTED_DOMAINS)
        self.assertGreaterEqual(len({i["articleType"] for i in self.catalog[:12]}), 10)

        # Confirm every catalog image exists on disk with HD resolution (max side >= 300)
        images_root = PUBLIC_CATALOG_DIR / "images"
        for item in self.catalog:
            fname = Path(str(item["image_url"])).name
            img_path = images_root / fname
            self.assertTrue(img_path.exists(), f"Missing image {img_path}")
            with Image.open(img_path) as im:
                self.assertGreaterEqual(max(im.size), 300, f"Low-res image {fname}: {im.size}")

    def test_metrics_endpoint_has_verified_kaggle_reports(self) -> None:
        r = self.client.get("/api/metrics")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertFalse(data["is_preview"])
        self.assertIsNotNone(data["baseline"])
        self.assertIsNotNone(data["finetuned"])
        self.assertIsNotNone(data["multidomain"])
        md = data["multidomain"]
        self.assertEqual(set(md["finetuned"]["per_domain"].keys()), EXPECTED_DOMAINS)
        self.assertGreater(md["finetuned"]["text_to_image"]["recall@1"], md["zero_shot"]["text_to_image"]["recall@1"])

    def test_multidomain_search_filters_and_no_zero_padding(self) -> None:
        # Turkish text search across all 4 domains
        r_hp = self.client.post(
            "/api/search",
            json={"query_text": "bluetooth kulaklık", "mode": "text", "top_k": 8},
        )
        self.assertEqual(r_hp.status_code, 200)
        res_hp = r_hp.json()["results"]
        self.assertGreaterEqual(len(res_hp), 1)
        self.assertEqual(res_hp[0]["domain"], "Electronics")
        self.assertTrue(all(float(x["score"]) > 0.05 for x in res_hp))

        r_kitchen = self.client.post(
            "/api/search",
            json={"query_text": "kahve makinesi", "mode": "text", "top_k": 8},
        )
        self.assertEqual(r_kitchen.status_code, 200)
        self.assertEqual(r_kitchen.json()["results"][0]["domain"], "Home & Kitchen")

        r_beauty = self.client.post(
            "/api/search",
            json={"query_text": "cilt serumu", "mode": "text", "top_k": 8},
        )
        self.assertEqual(r_beauty.status_code, 200)
        self.assertEqual(r_beauty.json()["results"][0]["domain"], "Beauty & Care")

        r_shirt = self.client.post(
            "/api/search",
            json={"query_text": "lacivert erkek gömlek", "mode": "text", "top_k": 5},
        )
        self.assertEqual(r_shirt.status_code, 200)
        self.assertEqual(r_shirt.json()["results"][0]["articleType"], "Shirts")

        # Domain filter check
        r_dom = self.client.post(
            "/api/search",
            json={"query_text": "", "mode": "hybrid", "domain": "Electronics", "top_k": 12},
        )
        self.assertEqual(r_dom.status_code, 200)
        dom_results = r_dom.json()["results"]
        self.assertEqual(len(dom_results), 12)
        self.assertTrue(all(x["domain"] == "Electronics" for x in dom_results))

        # No zero-score padding for narrow categories like "saat"
        r_watch = self.client.post(
            "/api/search",
            json={"query_text": "saat", "mode": "text", "top_k": 12},
        )
        self.assertEqual(r_watch.status_code, 200)
        watch_results = r_watch.json()["results"]
        self.assertGreaterEqual(len(watch_results), 1)
        self.assertTrue(all(float(x["score"]) > 0.05 for x in watch_results))

        # Visual search using a real Electronics item powered by Fine-Tuned SigLIP-768 neighbors
        hp = next(x for x in self.catalog if x["articleType"] == "Headphones")
        r_vis = self.client.post(
            "/api/search",
            json={"sample_product_id": hp["id"], "mode": "visual", "top_k": 4},
        )
        self.assertEqual(r_vis.status_code, 200)
        vis_body = r_vis.json()
        self.assertEqual(vis_body["visual_engine"], "siglip-768-multidomain")
        self.assertEqual(vis_body["results"][0]["id"], hp["id"])
        self.assertGreaterEqual(float(vis_body["results"][1]["score"]), 0.4)

    def test_cross_domain_mismatch_detection(self) -> None:
        hp = next(x for x in self.catalog if x["domain"] == "Electronics" and x["articleType"] == "Headphones")
        fashion = next(
            x
            for x in self.catalog
            if x["domain"] == "Fashion"
            and x["baseColour"].lower() != hp["baseColour"].lower()
        )

        # True match on Electronics item using ONLY seller title (as UI does)
        r_match = self.client.post(
            "/api/mismatch",
            json={
                "sample_product_id": hp["id"],
                "seller_title": hp["title"],
                "seller_category": "",
                "seller_colour": "",
            },
        )
        self.assertEqual(r_match.status_code, 200)
        self.assertEqual(r_match.json()["verdict"], "MATCH", r_match.json())
        self.assertGreater(r_match.json()["alignment_score"], 0.68)

        # Cross-domain mismatch: Electronics photo with Fashion title
        r_mis = self.client.post(
            "/api/mismatch",
            json={
                "sample_product_id": hp["id"],
                "seller_title": fashion["title"],
                "seller_category": "",
                "seller_colour": "",
            },
        )
        self.assertEqual(r_mis.status_code, 200)
        self.assertEqual(r_mis.json()["verdict"], "MISMATCH", r_mis.json())
        self.assertLess(r_mis.json()["alignment_score"], 0.55)

    def test_siglip_768_upload_embedding_and_out_of_catalog_gate(self) -> None:
        from api.server import STATE

        self.assertIsNotNone(STATE.siglip_item_matrix)
        self.assertIsNotNone(STATE.siglip_concept_matrix)

        # In-catalog Wallet embedding -> must return Wallets and zero Watches/Sports Shoes
        wallet = next(x for x in self.catalog if x["articleType"] == "Wallets")
        w_pos = STATE.siglip_id_to_pos[wallet["id"]]
        w_emb = STATE.siglip_item_matrix[w_pos].tolist()
        r_w = self.client.post(
            "/api/search",
            json={"image_embedding": w_emb, "mode": "visual", "top_k": 8},
        )
        self.assertEqual(r_w.status_code, 200)
        wb = r_w.json()
        self.assertEqual(wb["visual_engine"], "siglip-768-wasm-cpu")
        self.assertEqual(wb["detected_label"], "Cüzdan")
        self.assertTrue(wb["detected_in_catalog"])
        self.assertGreaterEqual(len(wb["results"]), 1)
        self.assertTrue(all(x["articleType"] == "Wallets" for x in wb["results"]))

        # Out-of-catalog concept embedding (UI Screenshot) -> must return empty results + reason
        doc_idx = next(i for i, c in enumerate(STATE.siglip_concepts) if c["key"] == "document")
        doc_emb = STATE.siglip_concept_matrix[doc_idx].tolist()
        r_out = self.client.post(
            "/api/search",
            json={"image_embedding": doc_emb, "mode": "visual", "top_k": 8},
        )
        self.assertEqual(r_out.status_code, 200)
        ob = r_out.json()
        self.assertEqual(ob["results"], [])
        self.assertFalse(ob["detected_in_catalog"])
        self.assertTrue(bool(ob.get("empty_reason")))


if __name__ == "__main__":
    unittest.main()
