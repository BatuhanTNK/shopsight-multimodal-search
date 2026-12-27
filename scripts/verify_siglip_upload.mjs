/**
 * Empirical calibration & verification script for Zero-GPU CPU SigLIP upload search.
 * Tests Batuhan's actual Downloads wallet `.webp`, 6 diverse catalog photos, and an
 * out-of-catalog UI screenshot PNG against `siglip_browser_index.json`.
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");
const CATALOG_DIR = path.join(PROJECT_ROOT, "frontend", "public", "catalog");
const IMAGES_DIR = path.join(CATALOG_DIR, "images");
const CATALOG_JSON = path.join(CATALOG_DIR, "catalog.json");
const INDEX_JSON = path.join(CATALOG_DIR, "siglip_browser_index.json");

const TRANSFORMERS_PATH = path.join(
  PROJECT_ROOT,
  "frontend",
  "node_modules",
  "@huggingface",
  "transformers",
  "dist",
  "transformers.node.mjs"
);

function decodeInt8Matrix(b64, scales, dim) {
  const buf = Buffer.from(b64, "base64");
  const i8 = new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const out = [];
  for (let i = 0; i < scales.length; i++) {
    const scale = scales[i];
    const vec = new Float32Array(dim);
    const off = i * dim;
    let norm = 0;
    for (let j = 0; j < dim; j++) {
      const v = i8[off + j] * scale;
      vec[j] = v;
      norm += v * v;
    }
    const denom = Math.max(Math.sqrt(norm), 1e-12);
    for (let j = 0; j < dim; j++) vec[j] /= denom;
    out.push(vec);
  }
  return out;
}

function l2Normalize(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  const d = Math.max(Math.sqrt(s), 1e-12);
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / d;
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

async function main() {
  const index = JSON.parse(fs.readFileSync(INDEX_JSON, "utf-8"));
  const catalog = JSON.parse(fs.readFileSync(CATALOG_JSON, "utf-8"));
  const catById = Object.fromEntries(catalog.map((x) => [String(x.id), x]));

  const itemVecs = decodeInt8Matrix(index.item_vectors_i8_b64, index.item_scales, index.dim);
  const conceptVecs = decodeInt8Matrix(
    index.concept_vectors_i8_b64,
    index.concepts.map((c) => c.scale),
    index.dim
  );

  const transformers = await import(pathToFileURL(TRANSFORMERS_PATH).href);
  const { AutoProcessor, SiglipVisionModel, RawImage, env } = transformers;
  env.allowLocalModels = false;

  console.log(`Loading ${index.model_id} (dtype=${index.dtype}, device=cpu)...`);
  const processor = await AutoProcessor.from_pretrained(index.model_id);
  const visionModel = await SiglipVisionModel.from_pretrained(index.model_id, {
    dtype: index.dtype,
    device: "cpu",
  });

  const walletPath = path.join(
    os.homedir(),
    "Downloads",
    "siyah-flotor-deri-cuzdan-p-1611etc24c01-002-cuzdan-hatemoglu-1611etc24c01-543337-26-B.webp"
  );
  const screenshotPath = path.join(
    os.homedir(),
    ".gemini",
    "antigravity",
    "brain",
    "8a497be1-2969-48d5-9918-8c1e206f01d3",
    "browser_evidence",
    "84ac81e4-71ed-4950-a64d-71dcbee32dc1",
    "final_step_106.png"
  );

  const pickByType = (t) => {
    const item = catalog.find((x) => x.articleType === t);
    return { name: `${t} (${item.title.slice(0, 35)})`, path: path.join(IMAGES_DIR, path.basename(item.image_url)), expected: t };
  };

  const tests = [
    { name: "WALLET (Downloads .webp)", path: walletPath, expected: "Wallets" },
    pickByType("Headphones"),
    pickByType("Sports Shoes"),
    pickByType("Watches"),
    pickByType("Dresses"),
    pickByType("Kitchen Appliances"),
    pickByType("Skincare"),
    { name: "OUT-OF-CATALOG (UI Screenshot PNG)", path: screenshotPath, expected: null },
  ];

  for (const t of tests) {
    if (!fs.existsSync(t.path)) {
      console.log(`\nSKIP (missing): ${t.name} -> ${t.path}`);
      continue;
    }
    const img = await RawImage.read(t.path);
    const inputs = await processor(img);
    const out = await visionModel(inputs);
    const q = l2Normalize(out.pooler_output.data);

    const cScores = index.concepts
      .map((c, i) => ({ ...c, score: dot(q, conceptVecs[i]) }))
      .sort((a, b) => b.score - a.score);

    const iScores = index.ids
      .map((id, i) => ({ id, item: catById[id], score: dot(q, itemVecs[i]) }))
      .sort((a, b) => b.score - a.score);

    const maxWrong = t.expected
      ? iScores.find((x) => x.item.articleType !== t.expected)
      : iScores[0];

    console.log(`\n=== ${t.name} ===`);
    console.log(
      "  TOP3 CONCEPTS:",
      cScores.slice(0, 3).map((c) => `${c.labelTr}[in=${c.inCatalog}](${c.score.toFixed(4)})`).join(" | ")
    );
    console.log(
      "  TOP5 ITEMS:",
      iScores.slice(0, 5).map((x) => `${x.item.articleType}:${(x.score * 100).toFixed(1)}%`).join(" | ")
    );
    if (maxWrong) {
      console.log(`  MAX WRONG: ${maxWrong.item.articleType} (${(maxWrong.score * 100).toFixed(1)}%)`);
    }
    const watchScore = iScores.find((x) => x.item.articleType === "Watches");
    const shoeScore = iScores.find((x) => x.item.articleType === "Sports Shoes");
    if (t.expected === "Wallets") {
      console.log(
        `  WALLET CHECK: max_watch=${(watchScore.score * 100).toFixed(1)}% | max_sport_shoe=${(shoeScore.score * 100).toFixed(1)}%`
      );
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
