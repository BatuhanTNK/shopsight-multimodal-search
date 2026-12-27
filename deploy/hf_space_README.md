---
title: ShopSight
emoji: 🔍
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

# ShopSight — Multimodal E-Ticaret Arama ve Uyumsuzluk Denetimi

**ShopSight**, `google/siglip-base-patch16-224` (Kaggle **2 × Tesla T4** üzerinde seçici katmanlı contrastive fine-tuning) ve **FAISS** tabanlı görsel/metin/hibrit ürün arama + satıcı görsel–başlık uyumsuzluk tespit stüdyosudur.

- **Text → Image `Recall@1`:** `%22.59` → **`%37.68`** (`+15.09 puan`)
- **Text → Image `Recall@10`:** `%63.91` → **`%87.02`** (`+23.11 puan`)
- **Mismatch `ROC-AUC`:** `0.9763` → **`0.9944`** (`F1: 0.9764`)
- **Kaynak Kod, Docker & FastAPI/FAISS Backend:** https://github.com/BatuhanTNK/shopsight-multimodal-search
