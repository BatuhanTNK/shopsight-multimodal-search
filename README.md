# ShopSight — Multimodal E-Ticaret Arama ve Uyumsuzluk Tespit Motoru

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages%20(221%20HD%20SKUs)-1d7347)](https://batuhantnk.github.io/shopsight-multimodal-search/)
![CI](https://github.com/BatuhanTNK/shopsight-multimodal-search/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Canlı Demo (Multi-Domain HD Gerçek Kaggle Fotoğrafları):** [batuhantnk.github.io/shopsight-multimodal-search](https://batuhantnk.github.io/shopsight-multimodal-search/) · Hugging Face Space: [huggingface.co/spaces/MaesTo41/shopsight](https://huggingface.co/spaces/MaesTo41/shopsight)

**ShopSight**, uçtan uca portföy **Multi-Domain E-Ticaret Görsel Arama & İlan Uyumsuzluk Denetimi** projesidir. **SigLIP (`google/siglip-base-patch16-224`)**, **Contrastive Fine-Tuning**, **FAISS** ve sadeleştirilmiş **React + Vite + Tailwind CSS + FastAPI** web demosu içerir:
- **Moda (`Fashion`):** 135 HD ürün (123 `420×560` giyim/ayakkabı/aksesuar stüdyo fotoğrafı + 12 HD **Cüzdan / `Wallets`**).
- **Elektronik (`Electronics`):** 44 HD ürün — Kulaklık, Hoparlör, Kamera, Akıllı Cihazlar (`lokeshparab/amazon-products-dataset`).
- **Ev & Yaşam (`Home & Kitchen`):** 22 HD ürün — Mutfak Aletleri, Ev Dekor & Mobilya.
- **Kozmetik (`Beauty & Care`):** 20 HD ürün — Cilt Bakımı, Makyaj & Parfüm.
- **Toplam Canlı Katalog:** 4 alan ve 21 ürün tipinden **221 adet doğrulanmış HD ürün fotoğrafı** (~5.6 MB).
- **Sıfır-GPU Tarayıcı İçi `SigLIP-768` Fotoğraf Yükleme Araması:** Dışarıdan herhangi bir fotoğraf (`.jpg`, `.png`, `.webp`) yüklendiğinde `@huggingface/transformers` + **`Xenova/siglip-base-patch16-224` (`q4`, salt CPU `device: "wasm"`, %0 GPU)** tarayıcıda gerçek 768-boyutlu görsel vektör üretir, 39 kavramlık zero-shot nesne tanıma (`Algılanan: Cüzdan` vb.) ve kalibre edilmiş güven eşiği uygular. Katalog dışı görüntülerde rastgele `%50` alakasız ürün göstermez.

## Doğrulanmış Kaggle GPU Sonuçları — Aşama 4 Multi-Domain (`9.886` ürün · 4 Alan · `983` test)

Canlı sitedeki **"Benzerlerini Bul"** görsel araması doğrudan bu eğitimden çıkarılan **gerçek 768-boyutlu Fine-Tuned Multi-Domain SigLIP** vektör komşuluklarını (`frontend/public/catalog/siglip_neighbors.json`) kullanır.

| Metrik / Alan | Zero-Shot Baseline | Fine-Tuned SigLIP | Değişim |
| :--- | :---: | :---: | :---: |
| **Genel Text → Image `Recall@1`** | `%74.67` | **`%80.26`** | **`+5.59 puan`** |
| **Genel Text → Image `Recall@5`** | `%95.73` | **`%98.07`** | **`+2.34 puan`** |
| **Genel Text → Image `Recall@10`** | `%98.47` | **`%99.69`** | **`+1.22 puan`** |
| **Genel Text → Image `MRR@10`** | `0.8360` | **`0.8785`** | **`+0.0425`** |
| **Moda (`Fashion`, 345 test) `Recall@1`** | `%58.55` | **`%70.72`** | **`+12.17 puan`** |
| **Elektronik (`Electronics`, 213 test) `Recall@1`** | `%76.53` | **`%78.87`** | **`+2.34 puan`** |
| **Ev & Yaşam (`Home & Kitchen`, 219 test) `Recall@1`** | `%85.84` | **`%88.58`** | **`+2.74 puan`** |
| **Kozmetik (`Beauty & Care`, 206 test) `Recall@1`** | `%89.32` | **`%89.81`** | **`+0.49 puan`** |
| **Uyumsuzluk `ROC-AUC` (Genel / Alanlar Arası)** | `0.9990` / `1.0000` | **`0.9994` / `1.0000`** | **`Best F1: 0.9919`** |

*Eğitim özeti: 3 epoch, efektif batch 128, `lr=1.5e-5`, üst 3 vision & text katmanı (`50.2M / 203.2M` parametre), `0` NaN batch, toplam süre `282.6s` (`~4.7 dk`, Kaggle `2 × Tesla T4`).*

## Doğrulanmış Kaggle GPU Sonuçları — Aşama 2–3 Moda (`44.419` ürün · `4.445` test)

| Görev / Metrik | Zero-Shot Baseline (Aşama 2) | Fine-Tuned SigLIP (Aşama 3) | Değişim |
| :--- | :---: | :---: | :---: |
| **Text → Image `Recall@1`** | `%22.59` | **`%37.68`** | **`+15.09 puan`** |
| **Text → Image `Recall@5`** | `%49.94` | **`%75.14`** | **`+25.20 puan`** |
| **Text → Image `Recall@10`** | `%63.91` | **`%87.02`** | **`+23.11 puan`** |
| **Text → Image `MRR@10`** | `0.3423` | **`0.5334`** | **`+0.1911`** |
| **Image → Text `Recall@1`** | `%21.35` | **`%38.16`** | **`+16.81 puan`** |
| **Image → Text `Recall@10`** | `%63.42` | **`%87.45`** | **`+24.03 puan`** |
| **Görsel Arama `Hit@1` (`articleType`)** | `%83.82` | **`%84.93`** | **`+1.11 puan`** |
| **Görsel Arama `Precision@5` (`articleType`)** | `%79.69` | **`%81.23`** | **`+1.54 puan`** |
| **Uyumsuzluk `ROC-AUC` (Genel)** | `0.9763` | **`0.9944`** | **`+0.0181`** |
| **Uyumsuzluk `Best F1` (Genel)** | `0.9294` | **`0.9764`** | **`+0.0470`** |
| **Uyumsuzluk `ROC-AUC` (Hard Negative)** | `0.9539` | **`0.9890`** | **`+0.0351`** |
| **Kosinüs Ayrımı (Pozitif / Hard Neg. / Easy Neg.)** | `+0.105` / `+0.017` / `-0.045` | **`+0.132` / `-0.005` / `-0.067`** | **Daha keskin ayrım** |

*Eğitim özeti: 3 epoch, efektif batch 128, `lr=1.5e-5`, üst 3 vision & text katmanı seçici çözme (`50.2M / 203.2M` parametre, %24.71), `0` atlanan NaN batch, toplam süre `1279.9s` (`~21.3 dk`, `2 × Tesla T4`).*

### Epoch Bazlı İlerleme (Validation: `4.445` ürün)
| Epoch | Train Loss | Val `Recall@1` | Val `Recall@5` | Val `MRR@10` | Süre |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.9072` | `%34.78` | `%69.16` | `0.4918` | `689.1s` |
| 2 | `0.6053` | `%37.89` | `%73.36` | `0.5281` | `231.3s` |
| 3 | `0.5013` | **`%38.65`** | **`%74.20`** | **`0.5364`** | `229.8s` |

## Proje Yapısı
- `src/shopsight/` — Modüler çekirdek Python paketi (`data.py`, `metrics.py`, `index.py`).
- `api/server.py` — FastAPI backend (`/api/health`, `/api/catalog`, `/api/search`, `/api/mismatch`, `/api/metrics`) + `frontend/dist` SPA sunumu.
- `frontend/` — 21st.dev tasarım dilinde React + Vite + Tailwind CSS + Framer Motion arayüzü (Açık / Koyu Stüdyo tema geçişli).
- `tests/` — Birim ve API entegrasyon testleri (`test_shopsight_core.py`, `test_api.py`).
- `kaggle_kernels/`
  - `01_gpu_and_data_check/` — Kaggle T4 x2 GPU donanım ve veri seti kontrolü.
  - `02_baseline_siglip_faiss/` — Zero-Shot `google/siglip-base-patch16-224` + FAISS baseline benchmark.
  - `03_finetune_siglip_contrastive/` — Hızlandırılmış seçici katmanlı Contrastive Fine-Tuning eğitimi (`num_workers=4`, ön-tokenize metin, hızlı PIL/NumPy ön işleme).
  - `04_multidomain_siglip/` — Moda + Elektronik + Ev & Yaşam + Kozmetik birleşik **Multi-Domain** SigLIP eğitim ve alan bazlı değerlendirme kerneli (Kaggle `GPU T4 x2` için hazır).
- `outputs/` — Doğrulanmış Kaggle JSON raporları (`02_baseline_siglip_faiss/` ve `03_finetune_siglip/`).

## Canlı Web Demosunu Başlatma
```powershell
cd frontend
npm install
npm run build
cd ..
$env:PYTHONPATH = "src;."
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```
Tarayıcıda `http://127.0.0.1:8000` adresini aç.

## Docker & Hugging Face Spaces Canlı Dağıtım

Çok aşamalı `Dockerfile` (React + Vite derlemesi + hafif `python:3.11-slim` FastAPI/FAISS imajı, port `7860`, non-root `UID 1000`) hem yerel Docker hem de **Hugging Face Spaces (Docker SDK)** ile doğrudan uyumludur.

### Docker ile Tek Komutta Çalıştırma
```bash
docker compose up --build
```
Ardından tarayıcıda `http://127.0.0.1:7860` adresini aç.

### Hugging Face Spaces (Ücretsiz Canlı Statik Demo)
Canlı demo, sıfır maliyet ve anlık açılış için `VITE_STATIC_DEMO=true` ile derlenip **Hugging Face Static Space** üzerinde yayındadır:
- Space sayfası: [https://huggingface.co/spaces/MaesTo41/shopsight](https://huggingface.co/spaces/MaesTo41/shopsight)
- Doğrudan uygulama: [https://maesto41-shopsight.static.hf.space/](https://maesto41-shopsight.static.hf.space/)

*(İstemci tarafı `staticDemoEngine.ts` + `browserSiglip.ts`, 221 ürünlük Multi-Domain HD kataloğunu, Türkçe/İngilizce arama motorunu, salt CPU WASM SigLIP-768 fotoğraf yükleme aramasını, alanlar arası uyumsuzluk denetimini ve gerçek Kaggle GPU JSON raporlarını tarayıcıda çalıştırır. Tam FastAPI + FAISS Docker sunucusu da yukarıdaki `docker compose up --build` komutuyla ve GitHub Actions CI ile doğrulanmıştır.)*

## Yerel Testler
```powershell
$env:PYTHONPATH = "src;."
python -m unittest discover -s tests -v
```
