/**
 * Build compact quantized SigLIP-768 index for ZERO-GPU in-browser WASM visual search.
 * Runs strictly on CPU (`device: "cpu"`, never CUDA/WebGPU/DirectML).
 *
 * Usage (from repo root):
 *   node scripts/build_siglip_browser_embeddings.mjs
 *   (optional env: SIGLIP_DTYPE=q4 or q8)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");
const CATALOG_DIR = path.join(PROJECT_ROOT, "frontend", "public", "catalog");
const IMAGES_DIR = path.join(CATALOG_DIR, "images");
const CATALOG_JSON = path.join(CATALOG_DIR, "catalog.json");
const OUT_INDEX = path.join(CATALOG_DIR, "siglip_browser_index.json");
const OUT_NEIGHBORS = path.join(CATALOG_DIR, "siglip_neighbors.json");

const TRANSFORMERS_PATH = path.join(
  PROJECT_ROOT,
  "frontend",
  "node_modules",
  "@huggingface",
  "transformers",
  "dist",
  "transformers.node.mjs"
);

const MODEL_ID = "Xenova/siglip-base-patch16-224";
const VISION_DTYPE = process.env.SIGLIP_DTYPE || "q4";
const TEXT_DTYPE = "q8";

// 21 in-catalog concepts + 18 out-of-catalog concepts for zero-shot object detection & gating
const CONCEPTS = [
  // In-catalog Fashion & Accessories (14)
  { key: "wallets", labelTr: "Cüzdan", prompt: "a studio product photo of a leather wallet or card holder", articleType: "Wallets", domain: "Fashion", inCatalog: true },
  { key: "shirts", labelTr: "Gömlek", prompt: "a studio product photo of a button-down shirt", articleType: "Shirts", domain: "Fashion", inCatalog: true },
  { key: "tshirts", labelTr: "Tişört", prompt: "a studio product photo of a short sleeve t-shirt", articleType: "Tshirts", domain: "Fashion", inCatalog: true },
  { key: "jackets", labelTr: "Ceket", prompt: "a studio product photo of a jacket or coat", articleType: "Jackets", domain: "Fashion", inCatalog: true },
  { key: "dresses", labelTr: "Elbise", prompt: "a studio product photo of a women dress", articleType: "Dresses", domain: "Fashion", inCatalog: true },
  { key: "jeans", labelTr: "Kot Pantolon", prompt: "a studio product photo of denim jeans pants", articleType: "Jeans", domain: "Fashion", inCatalog: true },
  { key: "sports_shoes", labelTr: "Spor Ayakkabı", prompt: "a studio product photo of running sports sneakers shoes", articleType: "Sports Shoes", domain: "Fashion", inCatalog: true },
  { key: "casual_shoes", labelTr: "Günlük Ayakkabı", prompt: "a studio product photo of casual sneakers or oxford shoes", articleType: "Casual Shoes", domain: "Fashion", inCatalog: true },
  { key: "sandals", labelTr: "Sandalet", prompt: "a studio product photo of open sandals footwear", articleType: "Sandals", domain: "Fashion", inCatalog: true },
  { key: "watches", labelTr: "Saat", prompt: "a studio product photo of a wristwatch", articleType: "Watches", domain: "Fashion", inCatalog: true },
  { key: "handbags", labelTr: "El / Omuz Çantası", prompt: "a studio product photo of a handbag purse or sling bag", articleType: "Handbags", domain: "Fashion", inCatalog: true },
  { key: "backpacks", labelTr: "Sırt Çantası", prompt: "a studio product photo of a backpack", articleType: "Backpacks", domain: "Fashion", inCatalog: true },
  { key: "sunglasses", labelTr: "Güneş Gözlüğü", prompt: "a studio product photo of sunglasses eyewear", articleType: "Sunglasses", domain: "Fashion", inCatalog: true },
  // In-catalog Electronics (4)
  { key: "headphones", labelTr: "Kulaklık", prompt: "a studio product photo of headphones earphones or earbuds", articleType: "Headphones", domain: "Electronics", inCatalog: true },
  { key: "speakers", labelTr: "Hoparlör", prompt: "a studio product photo of a bluetooth speaker or soundbar", articleType: "Speakers", domain: "Electronics", inCatalog: true },
  { key: "cameras", labelTr: "Kamera", prompt: "a studio product photo of a camera webcam or action camera", articleType: "Cameras", domain: "Electronics", inCatalog: true },
  { key: "smart_devices", labelTr: "Akıllı Cihaz / Bilgisayar", prompt: "a studio product photo of a keyboard mouse smartwatch monitor tablet or power bank", articleType: "Smart Devices", domain: "Electronics", inCatalog: true },
  // In-catalog Home & Kitchen (2)
  { key: "kitchen", labelTr: "Mutfak Aleti", prompt: "a studio product photo of a kitchen appliance kettle blender rice cooker toaster or coffee maker", articleType: "Kitchen Appliances", domain: "Home & Kitchen", inCatalog: true },
  { key: "home_decor", labelTr: "Ev Dekor / Mobilya", prompt: "a studio product photo of home decor desk table chair clock lamp or cushion", articleType: "Home Decor", domain: "Home & Kitchen", inCatalog: true },
  // In-catalog Beauty & Care (2)
  { key: "skincare", labelTr: "Cilt / Saç Bakımı", prompt: "a studio product photo of a skincare serum cream lotion face wash shampoo or bottle", articleType: "Skincare", domain: "Beauty & Care", inCatalog: true },
  { key: "makeup", labelTr: "Makyaj / Parfüm", prompt: "a studio product photo of lipstick makeup cosmetics eyeshadow eyeliner or perfume bottle", articleType: "Makeup & Fragrance", domain: "Beauty & Care", inCatalog: true },

  // Out-of-catalog concepts (18) — prevents false %50 matches for unrelated images!
  { key: "car", labelTr: "Araba / Araç", prompt: "a photo of a car automobile or truck", articleType: null, domain: null, inCatalog: false },
  { key: "bike", labelTr: "Bisiklet / Motosiklet", prompt: "a photo of a bicycle or motorcycle", articleType: null, domain: null, inCatalog: false },
  { key: "phone", labelTr: "Akıllı Telefon", prompt: "a photo of a smartphone mobile phone", articleType: null, domain: null, inCatalog: false },
  { key: "pet", labelTr: "Evcil Hayvan", prompt: "a photo of a cat dog bird or pet animal", articleType: null, domain: null, inCatalog: false },
  { key: "food", labelTr: "Yiyecek / İçecek", prompt: "a photo of food meal pizza fruit or drink", articleType: null, domain: null, inCatalog: false },
  { key: "instrument", labelTr: "Müzik Aleti", prompt: "a photo of a guitar piano or musical instrument", articleType: null, domain: null, inCatalog: false },
  { key: "book", labelTr: "Kitap", prompt: "a photo of a printed book or magazine", articleType: null, domain: null, inCatalog: false },
  { key: "building", labelTr: "Bina / Manzara", prompt: "a photo of a house building street or nature landscape", articleType: null, domain: null, inCatalog: false },
  { key: "portrait", labelTr: "İnsan Portresi", prompt: "a close-up portrait selfie of a person face", articleType: null, domain: null, inCatalog: false },
  { key: "toy", labelTr: "Oyuncak", prompt: "a photo of a children toy plush doll or lego", articleType: null, domain: null, inCatalog: false },
  { key: "document", labelTr: "Belge / Ekran Görüntüsü", prompt: "a computer website screenshot user interface document or text chart", articleType: null, domain: null, inCatalog: false },
  { key: "plant", labelTr: "Çiçek / Bitki", prompt: "a photo of a flower houseplant or tree", articleType: null, domain: null, inCatalog: false },
  { key: "belt", labelTr: "Kemer", prompt: "a studio product photo of a leather belt with buckle", articleType: null, domain: null, inCatalog: false },
  { key: "hat", labelTr: "Şapka / Bere", prompt: "a studio product photo of a baseball cap hat or beanie", articleType: null, domain: null, inCatalog: false },
  { key: "jewelry", labelTr: "Takı / Yüzük / Kolye", prompt: "a studio product photo of jewelry ring necklace or earrings", articleType: null, domain: null, inCatalog: false },
  { key: "ball", labelTr: "Spor Topu", prompt: "a photo of a soccer football or basketball", articleType: null, domain: null, inCatalog: false },
  { key: "stationery", labelTr: "Kırtasiye / Kalem", prompt: "a studio product photo of a pen notebook or stationery", articleType: null, domain: null, inCatalog: false },
  { key: "sofa", labelTr: "Koltuk / Kanepe", prompt: "a photo of a large living room sofa couch or bed", articleType: null, domain: null, inCatalog: false },
];

function l2Normalize(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  const denom = Math.max(Math.sqrt(sum), 1e-12);
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / denom;
  return out;
}

function quantizeMatrixToInt8Base64(vectors) {
  const n = vectors.length;
  const dim = vectors[0].length;
  const bytes = new Int8Array(n * dim);
  const scales = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    let maxAbs = 0;
    for (let j = 0; j < dim; j++) {
      const a = Math.abs(v[j]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 0 ? maxAbs / 127.0 : 1.0;
    scales[i] = Math.round(scale * 1e6) / 1e6;
    const offset = i * dim;
    for (let j = 0; j < dim; j++) {
      bytes[offset + j] = Math.max(-127, Math.min(127, Math.round(v[j] / scale)));
    }
  }
  const b64 = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
  return { b64, scales };
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

async function main() {
  const t0 = Date.now();
  const transformers = await import(pathToFileURL(TRANSFORMERS_PATH).href);
  const { AutoProcessor, AutoTokenizer, SiglipVisionModel, SiglipTextModel, RawImage, env } = transformers;

  env.allowLocalModels = false;

  console.log(`Loading ${MODEL_ID} (vision dtype=${VISION_DTYPE}, text dtype=${TEXT_DTYPE}, device=cpu)...`);
  const [processor, tokenizer, visionModel, textModel] = await Promise.all([
    AutoProcessor.from_pretrained(MODEL_ID),
    AutoTokenizer.from_pretrained(MODEL_ID),
    SiglipVisionModel.from_pretrained(MODEL_ID, { dtype: VISION_DTYPE, device: "cpu" }),
    SiglipTextModel.from_pretrained(MODEL_ID, { dtype: TEXT_DTYPE, device: "cpu" }),
  ]);

  const catalog = JSON.parse(fs.readFileSync(CATALOG_JSON, "utf-8"));
  console.log(`Encoding ${catalog.length} catalog HD images strictly on CPU...`);

  const itemIds = [];
  const itemVectors = [];
  for (let i = 0; i < catalog.length; i++) {
    const item = catalog[i];
    const fname = path.basename(item.image_url);
    const imgPath = path.join(IMAGES_DIR, fname);
    const image = await RawImage.read(imgPath);
    const inputs = await processor(image);
    const out = await visionModel(inputs);
    const vec = l2Normalize(out.pooler_output.data);
    itemIds.push(String(item.id));
    itemVectors.push(vec);
    if ((i + 1) % 30 === 0 || i === catalog.length - 1) {
      console.log(`  Encoded ${i + 1}/${catalog.length} images (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    }
  }

  console.log(`Encoding ${CONCEPTS.length} zero-shot concepts with SiglipTextModel (CPU)...`);
  const prompts = CONCEPTS.map((c) => c.prompt);
  const textInputs = tokenizer(prompts, { padding: "max_length", truncation: true });
  const textOut = await textModel(textInputs);
  const dim = itemVectors[0].length;
  const conceptData = textOut.pooler_output.data;
  const conceptVectors = [];
  for (let i = 0; i < CONCEPTS.length; i++) {
    const slice = conceptData.subarray(i * dim, (i + 1) * dim);
    conceptVectors.push(l2Normalize(slice));
  }

  const itemQ = quantizeMatrixToInt8Base64(itemVectors);
  const conceptQ = quantizeMatrixToInt8Base64(conceptVectors);

  const indexPayload = {
    model_id: MODEL_ID,
    dtype: VISION_DTYPE,
    dim,
    count: itemIds.length,
    ids: itemIds,
    item_scales: itemQ.scales,
    item_vectors_i8_b64: itemQ.b64,
    concepts: CONCEPTS.map((c, idx) => ({
      key: c.key,
      labelTr: c.labelTr,
      articleType: c.articleType,
      domain: c.domain,
      inCatalog: c.inCatalog,
      scale: conceptQ.scales[idx],
    })),
    concept_vectors_i8_b64: conceptQ.b64,
  };

  fs.writeFileSync(OUT_INDEX, JSON.stringify(indexPayload));
  console.log(
    `Saved ${OUT_INDEX} (${(fs.statSync(OUT_INDEX).size / 1024).toFixed(1)} KB, ${itemIds.length} items, ${CONCEPTS.length} concepts)`
  );

  // Build / refresh siglip_neighbors.json so every catalog ID (including new Wallets) has top-20 neighbors
  let existingNeighbors = {};
  if (fs.existsSync(OUT_NEIGHBORS)) {
    existingNeighbors = JSON.parse(fs.readFileSync(OUT_NEIGHBORS, "utf-8"));
  }
  const validIdSet = new Set(itemIds);
  const mergedNeighbors = {};
  const topK = Math.min(20, itemIds.length);
  let preservedCount = 0;
  let computedCount = 0;

  for (let i = 0; i < itemIds.length; i++) {
    const id = itemIds[i];
    const existing = existingNeighbors[id];
    const validExisting = Array.isArray(existing)
      ? existing.filter(([nid]) => validIdSet.has(String(nid)))
      : [];
    // If existing Kaggle fine-tuned neighbors are mostly intact for this ID, keep them; otherwise compute fresh SigLIP-768 neighbors
    if (validExisting.length >= 15) {
      mergedNeighbors[id] = validExisting.slice(0, topK);
      preservedCount++;
    } else {
      const scored = [];
      for (let j = 0; j < itemIds.length; j++) {
        scored.push([itemIds[j], Math.round(Math.max(0, Math.min(1, dot(itemVectors[i], itemVectors[j]))) * 10000) / 10000]);
      }
      scored.sort((a, b) => b[1] - a[1]);
      mergedNeighbors[id] = scored.slice(0, topK);
      computedCount++;
    }
  }

  fs.writeFileSync(OUT_NEIGHBORS, JSON.stringify(mergedNeighbors));
  console.log(
    `Updated ${OUT_NEIGHBORS} (${(fs.statSync(OUT_NEIGHBORS).size / 1024).toFixed(1)} KB | preserved=${preservedCount}, computed=${computedCount})`
  );
  console.log(`Total elapsed: ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}

main().catch((err) => {
  console.error("FAILED:", err);
  process.exit(1);
});
