import baselineMetrics from "../../../outputs/02_baseline_siglip_faiss/baseline_metrics.json";
import finetunedMetrics from "../../../outputs/03_finetune_siglip/finetuned_metrics.json";
import trainingHistory from "../../../outputs/03_finetune_siglip/training_history.json";
import multidomainMetrics from "../../../outputs/04_multidomain_siglip/multidomain_metrics.json";
import rawCatalog from "../../public/catalog/catalog.json";
import rawSiglipNeighbors from "../../public/catalog/siglip_neighbors.json";
import rawSiglipBrowserIndex from "../../public/catalog/siglip_browser_index.json";
import type {
  HealthPayload,
  MetricsPayload,
  MismatchResponse,
  ProductItem,
  SearchMode,
  SearchResponse,
} from "../types";

interface RealCatalogEntry extends ProductItem {
  rgb?: [number, number, number];
}

const CATALOG_ITEMS = rawCatalog as RealCatalogEntry[];
const SIGLIP_NEIGHBORS = rawSiglipNeighbors as unknown as Record<string, [string, number][]>;

interface SiglipConceptMeta {
  key: string;
  labelTr: string;
  articleType: string | null;
  domain: string | null;
  inCatalog: boolean;
  scale: number;
}

interface SiglipBrowserIndexRaw {
  model_id: string;
  dtype: string;
  dim: number;
  count: number;
  ids: string[];
  item_scales: number[];
  item_vectors_i8_b64: string;
  concepts: SiglipConceptMeta[];
  concept_vectors_i8_b64: string;
}

const SIGLIP_INDEX_RAW = rawSiglipBrowserIndex as SiglipBrowserIndexRaw;

const MIN_VISUAL_SIM = 0.56;
const OUT_OF_CATALOG_SIM_FLOOR = 0.72;
const CONCEPT_MARGIN_STRICT = 0.015;

const ARTICLE_FAMILY: Record<string, string[]> = {
  "Sports Shoes": ["Sports Shoes", "Casual Shoes", "Sandals"],
  "Casual Shoes": ["Casual Shoes", "Sports Shoes", "Sandals"],
  Sandals: ["Sandals", "Casual Shoes"],
  Skincare: ["Skincare", "Makeup & Fragrance"],
  "Makeup & Fragrance": ["Makeup & Fragrance", "Skincare"],
  Handbags: ["Handbags", "Backpacks"],
  Backpacks: ["Backpacks", "Handbags"],
};

let decodedSiglipCache: {
  itemVecs: Float32Array[];
  conceptVecs: Float32Array[];
  idToPos: Record<string, number>;
} | null = null;

function decodeBase64Int8Matrix(b64: string, scales: number[], dim: number): Float32Array[] {
  const binary = atob(b64);
  const u8 = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) u8[i] = binary.charCodeAt(i);
  const i8 = new Int8Array(u8.buffer);
  const out: Float32Array[] = [];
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

function getDecodedSiglipIndex() {
  if (!decodedSiglipCache) {
    const itemVecs = decodeBase64Int8Matrix(
      SIGLIP_INDEX_RAW.item_vectors_i8_b64,
      SIGLIP_INDEX_RAW.item_scales,
      SIGLIP_INDEX_RAW.dim
    );
    const conceptVecs = decodeBase64Int8Matrix(
      SIGLIP_INDEX_RAW.concept_vectors_i8_b64,
      SIGLIP_INDEX_RAW.concepts.map((c) => c.scale),
      SIGLIP_INDEX_RAW.dim
    );
    const idToPos: Record<string, number> = {};
    SIGLIP_INDEX_RAW.ids.forEach((id, i) => {
      idToPos[String(id)] = i;
    });
    decodedSiglipCache = { itemVecs, conceptVecs, idToPos };
  }
  return decodedSiglipCache;
}

function dotF32(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

const COLOUR_RGB_REF: Record<string, [number, number, number]> = {
  "navy blue": [29, 45, 80],
  navy: [29, 45, 80],
  black: [24, 24, 27],
  white: [242, 242, 240],
  red: [185, 38, 46],
  green: [38, 128, 72],
  olive: [78, 97, 62],
  beige: [214, 196, 168],
  cream: [235, 224, 200],
  grey: [118, 122, 130],
  blue: [47, 102, 179],
  silver: [188, 194, 204],
  brown: [122, 82, 54],
  pink: [219, 112, 147],
  purple: [118, 66, 156],
  yellow: [224, 190, 52],
  orange: [224, 118, 42],
  maroon: [112, 31, 48],
  gold: [198, 162, 64],
  tan: [176, 134, 92],
};

const SYNONYMS: Record<string, string[]> = {
  lacivert: ["navy", "navy blue", "blue"],
  mavi: ["blue"],
  siyah: ["black"],
  beyaz: ["white"],
  kırmızı: ["red"],
  kirmizi: ["red"],
  yeşil: ["green", "olive"],
  yesil: ["green", "olive"],
  haki: ["olive"],
  bej: ["beige", "cream"],
  krem: ["cream", "beige", "moisturizer", "lotion", "skincare"],
  gri: ["grey", "silver"],
  gümüş: ["silver", "grey"],
  gumus: ["silver", "grey"],
  kahverengi: ["brown", "tan"],
  bordo: ["maroon"],
  pembe: ["pink"],
  mor: ["purple"],
  sarı: ["yellow"],
  sari: ["yellow"],
  turuncu: ["orange"],
  altın: ["gold"],
  altin: ["gold"],
  gömlek: ["shirts", "shirt"],
  gomlek: ["shirts", "shirt"],
  shirt: ["shirts"],
  tişört: ["tshirts", "tshirt", "t-shirt"],
  tisort: ["tshirts", "tshirt", "t-shirt"],
  tshirt: ["tshirts"],
  ceket: ["jackets", "jacket"],
  mont: ["jackets", "jacket"],
  jacket: ["jackets"],
  elbise: ["dresses", "dress"],
  dress: ["dresses"],
  kot: ["jeans", "denim"],
  jean: ["jeans"],
  pantolon: ["jeans"],
  ayakkabı: ["shoes", "sports", "casual", "sandals"],
  ayakkabi: ["shoes", "sports", "casual", "sandals"],
  koşu: ["sports", "running", "shoes"],
  kosu: ["sports", "running", "shoes"],
  running: ["sports", "shoes"],
  spor: ["sports", "shoes"],
  sandalet: ["sandals"],
  saat: ["watches", "watch"],
  watch: ["watches"],
  çanta: ["handbags", "backpacks", "bags"],
  canta: ["handbags", "backpacks", "bags"],
  cüzdan: ["wallets", "wallet", "leather"],
  cuzdan: ["wallets", "wallet", "leather"],
  wallet: ["wallets"],
  sırt: ["backpacks", "backpack"],
  sirt: ["backpacks", "backpack"],
  gözlük: ["sunglasses"],
  gozluk: ["sunglasses"],
  güneş: ["sunglasses"],
  gunes: ["sunglasses"],
  erkek: ["men"],
  kadın: ["women"],
  kadin: ["women"],
  günlük: ["casual"],
  gunluk: ["casual"],
  klasik: ["formal"],
  ofis: ["formal"],
  parti: ["party"],
  // Multi-domain macro aliases
  moda: ["fashion", "apparel", "footwear"],
  giyim: ["fashion", "apparel"],
  kıyafet: ["fashion", "apparel"],
  kiyafet: ["fashion", "apparel"],
  // Electronics
  elektronik: ["electronics", "tech"],
  teknoloji: ["electronics", "tech"],
  kulaklık: ["headphones", "headphone", "earphone", "earphones", "earbud", "earbuds", "headset", "neckband", "audio"],
  kulaklik: ["headphones", "headphone", "earphone", "earphones", "earbud", "earbuds", "headset", "neckband", "audio"],
  earbud: ["headphones", "earbuds"],
  earbuds: ["headphones", "earbud"],
  earphone: ["headphones", "earphones"],
  earphones: ["headphones", "earphone"],
  headset: ["headphones"],
  headphone: ["headphones"],
  hoparlör: ["speakers", "speaker", "soundbar", "audio"],
  hoparlor: ["speakers", "speaker", "soundbar", "audio"],
  speaker: ["speakers"],
  soundbar: ["speakers"],
  kamera: ["cameras", "camera", "dslr", "webcam", "photography"],
  camera: ["cameras"],
  fotoğraf: ["cameras", "photography"],
  fotograf: ["cameras", "photography"],
  klavye: ["keyboard", "smart devices"],
  keyboard: ["keyboard", "smart devices"],
  mouse: ["mouse", "smart devices"],
  fare: ["mouse", "smart devices"],
  akıllı: ["smart", "smartwatch", "smart devices"],
  akilli: ["smart", "smartwatch", "smart devices"],
  kablosuz: ["wireless", "bluetooth"],
  bluetooth: ["bluetooth", "wireless", "headphones", "speakers"],
  bilgisayar: ["laptop", "monitor", "keyboard", "mouse", "smart devices"],
  laptop: ["laptop", "smart devices"],
  tablet: ["tablet", "smart devices"],
  şarj: ["power bank", "smart devices"],
  sarj: ["power bank", "smart devices"],
  powerbank: ["power bank", "smart devices"],
  monitör: ["monitor", "smart devices"],
  monitor: ["monitor", "smart devices"],
  // Home & Kitchen
  ev: ["home", "home & kitchen", "home decor"],
  yaşam: ["home", "home & kitchen"],
  yasam: ["home", "home & kitchen"],
  mutfak: ["kitchen", "kitchen appliances", "home & kitchen"],
  kitchen: ["kitchen", "kitchen appliances", "home & kitchen"],
  kahve: ["coffee", "espresso", "kettle", "kitchen appliances"],
  coffee: ["coffee", "espresso", "kitchen appliances"],
  kettle: ["kettle", "kitchen appliances"],
  su: ["kettle"],
  blender: ["blender", "mixer", "grinder", "kitchen appliances"],
  mikser: ["mixer", "blender", "grinder", "kitchen appliances"],
  tost: ["toaster", "sandwich", "kitchen appliances"],
  dekor: ["home decor", "decor", "lamp", "vase", "clock"],
  dekorasyon: ["home decor", "decor", "lamp", "vase", "clock"],
  lamba: ["lamp", "home decor"],
  aydınlatma: ["lamp", "home decor"],
  aydinlatma: ["lamp", "home decor"],
  mobilya: ["furniture", "chair", "desk", "table", "shelf", "home decor"],
  sandalye: ["chair", "stool", "home decor"],
  koltuk: ["chair", "stool", "home decor"],
  masa: ["desk", "table", "home decor"],
  fırın: ["air fryer", "kitchen appliances"],
  firin: ["air fryer", "kitchen appliances"],
  airfryer: ["air fryer", "kitchen appliances"],
  elektrikli: ["electric", "appliances", "kitchen appliances"],
  // Beauty & Care
  kozmetik: ["beauty", "beauty & care", "skincare", "makeup", "fragrance"],
  güzellik: ["beauty", "beauty & care", "skincare", "makeup"],
  guzellik: ["beauty", "beauty & care", "skincare", "makeup"],
  bakım: ["beauty", "skincare", "cream", "serum"],
  bakim: ["beauty", "skincare", "cream", "serum"],
  cilt: ["skincare", "serum", "cream", "moisturizer", "cleanser", "face"],
  serum: ["serum", "skincare"],
  nemlendirici: ["moisturizer", "lotion", "cream", "skincare"],
  makyaj: ["makeup", "lipstick", "foundation", "mascara", "palette", "eyeshadow"],
  ruj: ["lipstick", "lip", "makeup"],
  fondöten: ["foundation", "makeup"],
  fondoten: ["foundation", "makeup"],
  parfüm: ["perfume", "fragrance", "eau", "parfum"],
  parfum: ["perfume", "fragrance", "eau", "parfum"],
  şampuan: ["shampoo", "conditioner", "skincare"],
  sampuan: ["shampoo", "conditioner", "skincare"],
  saç: ["shampoo", "conditioner", "oil", "hair"],
  sac: ["shampoo", "conditioner", "oil", "hair"],
};

function tokenize(text: string): Set<string> {
  const cleaned = text.toLowerCase().replace(/[^a-z0-9çğıöşü\- ]/g, " ");
  const out = new Set<string>();
  for (const tok of cleaned.split(/\s+/).filter(Boolean)) {
    out.add(tok);
    if (SYNONYMS[tok]) {
      for (const m of SYNONYMS[tok]) {
        out.add(m);
        for (const p of m.split(" ")) out.add(p);
      }
    }
    if (tok.endsWith("s") && tok.length > 3) out.add(tok.slice(0, -1));
  }
  return out;
}

const DOMAINS = [...new Set(CATALOG_ITEMS.map((i) => (i.domain || "Fashion").toLowerCase()))].sort();
const MASTER_CATS = [...new Set(CATALOG_ITEMS.map((i) => i.masterCategory.toLowerCase()).filter(Boolean))].sort();
const SUB_CATS = [...new Set(CATALOG_ITEMS.map((i) => i.subCategory.toLowerCase()).filter(Boolean))].sort();
const ARTICLE_TYPES = [...new Set(CATALOG_ITEMS.map((i) => i.articleType.toLowerCase()).filter(Boolean))].sort();
const COLOURS = [...new Set(CATALOG_ITEMS.map((i) => i.baseColour.toLowerCase()).filter(Boolean))].sort();
const GENDERS = [...new Set(CATALOG_ITEMS.map((i) => i.gender.toLowerCase()).filter(Boolean))].sort();
const USAGES = [...new Set(CATALOG_ITEMS.map((i) => i.usage.toLowerCase()).filter(Boolean))].sort();

const TITLE_TOKEN_SET = new Set<string>();
for (const item of CATALOG_ITEMS) {
  for (const tok of tokenize(item.title)) {
    if (tok.length >= 3) TITLE_TOKEN_SET.add(tok);
  }
}
const TITLE_TOKENS = [...TITLE_TOKEN_SET].sort();

const DIM_KEYS: string[] = [
  ...DOMAINS.map((d) => `dom:${d}`),
  ...MASTER_CATS.map((c) => `cat:${c}`),
  ...SUB_CATS.map((s) => `sub:${s}`),
  ...ARTICLE_TYPES.map((a) => `art:${a}`),
  ...COLOURS.map((c) => `col:${c}`),
  ...GENDERS.map((g) => `gen:${g}`),
  ...USAGES.map((u) => `use:${u}`),
  ...TITLE_TOKENS.map((t) => `tok:${t}`),
  "rgb:r",
  "rgb:g",
  "rgb:b",
];
const DIM_INDEX: Record<string, number> = Object.fromEntries(DIM_KEYS.map((k, i) => [k, i]));

function l2Normalize(vec: number[]): number[] {
  const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
  const denom = Math.max(norm, 1e-12);
  return vec.map((v) => v / denom);
}

function dot(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function encodeProductVec(item: RealCatalogEntry): number[] {
  const vec = new Array(DIM_KEYS.length).fill(0);
  const set = (k: string, val: number) => {
    const idx = DIM_INDEX[k];
    if (idx !== undefined) vec[idx] = Math.max(vec[idx], val);
  };
  set(`dom:${(item.domain || "Fashion").toLowerCase()}`, 1.6);
  set(`cat:${item.masterCategory.toLowerCase()}`, 1.5);
  set(`sub:${item.subCategory.toLowerCase()}`, 1.3);
  set(`art:${item.articleType.toLowerCase()}`, 2.6);
  set(`col:${item.baseColour.toLowerCase()}`, 2.2);
  set(`gen:${item.gender.toLowerCase()}`, 0.85);
  set(`use:${item.usage.toLowerCase()}`, 0.9);
  for (const tok of tokenize(item.title)) {
    set(`tok:${tok}`, 0.9);
  }
  if (item.rgb && item.rgb.length === 3) {
    vec[DIM_INDEX["rgb:r"]] = (item.rgb[0] / 255) * 1.4;
    vec[DIM_INDEX["rgb:g"]] = (item.rgb[1] / 255) * 1.4;
    vec[DIM_INDEX["rgb:b"]] = (item.rgb[2] / 255) * 1.4;
  }
  return l2Normalize(vec);
}

function encodeTextVec(text: string): number[] {
  const tokens = tokenize(text);
  const vec = new Array(DIM_KEYS.length).fill(0);
  const set = (k: string, val: number) => {
    const idx = DIM_INDEX[k];
    if (idx !== undefined) vec[idx] = Math.max(vec[idx], val);
  };
  for (const dm of DOMAINS) {
    const parts = dm.replace(/&/g, " ").split(/\s+/).filter((p) => p.length >= 3);
    if (tokens.has(dm) || (parts.length > 0 && parts.every((p) => tokens.has(p))) || parts.some((p) => p.length >= 4 && tokens.has(p))) {
      set(`dom:${dm}`, 1.8);
    }
  }
  for (const mc of MASTER_CATS) {
    const parts = mc.replace(/&/g, " ").split(/\s+/).filter((p) => p.length >= 3);
    if (tokens.has(mc) || parts.some((p) => p.length >= 4 && tokens.has(p))) set(`cat:${mc}`, 1.5);
  }
  for (const sc of SUB_CATS) {
    if (tokens.has(sc) || sc.replace(/&/g, " ").split(/\s+/).some((p) => p.length >= 4 && tokens.has(p))) set(`sub:${sc}`, 1.2);
  }
  for (const at of ARTICLE_TYPES) {
    const parts = at.replace(/&/g, " ").split(/\s+/).filter(Boolean);
    if (tokens.has(at) || (parts.length > 0 && parts.every((p) => tokens.has(p))) || (parts.length === 1 && tokens.has(parts[0].replace(/s$/, "")))) {
      set(`art:${at}`, 2.8);
    } else if (parts.some((p) => p.length >= 4 && tokens.has(p))) {
      set(`art:${at}`, 1.8);
    }
  }
  for (const co of COLOURS) {
    const parts = co.split(" ");
    if (tokens.has(co) || parts.every((p) => tokens.has(p)) || (parts[0].length >= 4 && tokens.has(parts[0]))) {
      set(`col:${co}`, 2.3);
      const ref = COLOUR_RGB_REF[co] ?? COLOUR_RGB_REF[parts[0]];
      if (ref) {
        vec[DIM_INDEX["rgb:r"]] = (ref[0] / 255) * 1.2;
        vec[DIM_INDEX["rgb:g"]] = (ref[1] / 255) * 1.2;
        vec[DIM_INDEX["rgb:b"]] = (ref[2] / 255) * 1.2;
      }
    }
  }
  for (const ge of GENDERS) if (tokens.has(ge)) set(`gen:${ge}`, 0.9);
  for (const us of USAGES) if (tokens.has(us)) set(`use:${us}`, 0.95);
  for (const tok of tokens) set(`tok:${tok}`, 1.15);

  if (vec.every((v) => v === 0)) return l2Normalize(vec.map(() => 0.05));
  return l2Normalize(vec);
}

async function encodeImageDataUrl(dataUrl: string): Promise<{ vec: number[]; colour: string }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = 48;
      canvas.height = 48;
      const ctx = canvas.getContext("2d");
      let rSum = 0, gSum = 0, bSum = 0, count = 0;
      if (ctx) {
        ctx.drawImage(img, 0, 0, 48, 48);
        const data = ctx.getImageData(0, 0, 48, 48).data;
        for (let i = 0; i < data.length; i += 4) {
          const avg = (data[i] + data[i + 1] + data[i + 2]) / 3;
          if (avg < 242) {
            rSum += data[i];
            gSum += data[i + 1];
            bSum += data[i + 2];
            count++;
          }
        }
      }
      const meanR = count > 20 ? rSum / count : 128;
      const meanG = count > 20 ? gSum / count : 128;
      const meanB = count > 20 ? bSum / count : 128;

      let bestCol = "grey";
      let bestDist = Infinity;
      for (const [col, [tr, tg, tb]] of Object.entries(COLOUR_RGB_REF)) {
        const d = Math.hypot(meanR - tr, meanG - tg, meanB - tb);
        if (d < bestDist) {
          bestDist = d;
          bestCol = col;
        }
      }
      const vec = new Array(DIM_KEYS.length).fill(0);
      if (DIM_INDEX[`col:${bestCol}`] !== undefined) vec[DIM_INDEX[`col:${bestCol}`]] = 2.2;
      vec[DIM_INDEX["rgb:r"]] = (meanR / 255) * 1.5;
      vec[DIM_INDEX["rgb:g"]] = (meanG / 255) * 1.5;
      vec[DIM_INDEX["rgb:b"]] = (meanB / 255) * 1.5;
      resolve({ vec: l2Normalize(vec), colour: bestCol });
    };
    img.onerror = () => resolve({ vec: encodeTextVec("grey"), colour: "grey" });
    img.src = dataUrl;
  });
}

const CATALOG_VECS: number[][] = CATALOG_ITEMS.map(encodeProductVec);
const ID_TO_IDX: Record<string, number> = Object.fromEntries(
  CATALOG_ITEMS.map((item, idx) => [String(item.id), idx])
);

export function getStaticHealth(): HealthPayload {
  return {
    status: "ok",
    mode: "real_kaggle_catalog",
    backend: "vector-js",
    catalog_size: CATALOG_ITEMS.length,
    has_baseline_metrics: true,
    has_finetuned_metrics: true,
    model_name: "google/siglip-base-patch16-224",
  };
}

export function getStaticCatalog() {
  return {
    mode: "real_kaggle_catalog",
    total: CATALOG_ITEMS.length,
    items: CATALOG_ITEMS,
    filters: {
      domains: [...new Set(CATALOG_ITEMS.map((i) => i.domain || "Fashion"))].sort(),
      genders: [...new Set(CATALOG_ITEMS.map((i) => i.gender))].sort(),
      categories: [...new Set(CATALOG_ITEMS.map((i) => i.masterCategory))].sort(),
      colours: [...new Set(CATALOG_ITEMS.map((i) => i.baseColour))].sort(),
    },
  };
}

export function getStaticMetrics(): MetricsPayload {
  return {
    is_preview: false,
    mode: "real_kaggle_catalog",
    baseline: baselineMetrics as MetricsPayload["baseline"],
    finetuned: finetunedMetrics as MetricsPayload["finetuned"],
    training_history: trainingHistory as MetricsPayload["training_history"],
    multidomain: multidomainMetrics as MetricsPayload["multidomain"],
  };
}

export async function runStaticSearch(params: {
  query_text: string;
  sample_product_id?: string | null;
  image_base64?: string | null;
  image_embedding?: number[] | null;
  mode: SearchMode;
  alpha: number;
  top_k?: number;
  domain?: string | null;
  gender?: string | null;
  masterCategory?: string | null;
  baseColour?: string | null;
}): Promise<SearchResponse> {
  const t0 = performance.now();
  // Real 768-dim SigLIP WASM CPU upload search + zero-shot object detection + confidence gate
  if (
    params.image_embedding &&
    params.image_embedding.length === SIGLIP_INDEX_RAW.dim
  ) {
    const { itemVecs, conceptVecs, idToPos } = getDecodedSiglipIndex();
    const qEmb = params.image_embedding;

    const conceptScores = SIGLIP_INDEX_RAW.concepts
      .map((c, idx) => ({ ...c, score: dotF32(qEmb, conceptVecs[idx]) }))
      .sort((a, b) => b.score - a.score);
    const top1 = conceptScores[0];
    const top2 = conceptScores[1];
    const margin = top1 && top2 ? top1.score - top2.score : 0;

    // Score all catalog items via genuine 768-d cosine similarity
    const txtVec = params.query_text.trim() ? encodeTextVec(params.query_text) : null;
    const rawScored = CATALOG_ITEMS.map((item, idx) => {
      const pos = idToPos[String(item.id)];
      const visScore = pos !== undefined ? Math.max(0, Math.min(1, dotF32(qEmb, itemVecs[pos]))) : 0;
      const txtScore = txtVec ? Math.max(0, Math.min(1, dot(txtVec, CATALOG_VECS[idx]))) : 0;
      const score =
        params.mode === "hybrid" && txtVec
          ? params.alpha * visScore + (1 - params.alpha) * txtScore
          : visScore;
      return { item, visScore, txtScore, score };
    })
      .filter(({ item }) => {
        if (params.domain && (item.domain || "Fashion").toLowerCase() !== params.domain.toLowerCase()) return false;
        if (params.gender && item.gender.toLowerCase() !== params.gender.toLowerCase()) return false;
        if (params.masterCategory && item.masterCategory.toLowerCase() !== params.masterCategory.toLowerCase()) return false;
        if (params.baseColour && item.baseColour.toLowerCase() !== params.baseColour.toLowerCase()) return false;
        return true;
      })
      .sort((a, b) => b.score - a.score);

    const maxVis = rawScored.length > 0 ? Math.max(...rawScored.map((r) => r.visScore)) : 0;

    // Out-of-catalog rejection gate
    if (top1 && !top1.inCatalog && maxVis < OUT_OF_CATALOG_SIM_FLOOR) {
      return {
        latency_ms: Math.round((performance.now() - t0) * 100) / 100,
        backend: "siglip-wasm-cpu",
        visual_engine: "siglip-768-wasm-cpu",
        mode: params.mode,
        catalog_mode: "real_kaggle_catalog",
        detected_label: top1.labelTr,
        detected_in_catalog: false,
        empty_reason: `Görselde "${top1.labelTr}" algılandı; katalogda bu kategoride eşleşen ürün bulunamadı.`,
        count: 0,
        results: [],
      };
    }

    // Apply visual similarity floor
    let kept = rawScored.filter((r) => r.visScore >= MIN_VISUAL_SIM);

    // Enforce category-family consistency when top zero-shot concept is clearly confident
    if (
      top1 &&
      top1.inCatalog &&
      top1.articleType &&
      (margin >= CONCEPT_MARGIN_STRICT || top1.score >= 0.03)
    ) {
      const allowed = new Set(ARTICLE_FAMILY[top1.articleType] ?? [top1.articleType]);
      const famMatches = kept.filter((r) => allowed.has(r.item.articleType));
      if (famMatches.length >= 1) {
        kept = famMatches;
      }
    }

    if (kept.length === 0) {
      return {
        latency_ms: Math.round((performance.now() - t0) * 100) / 100,
        backend: "siglip-wasm-cpu",
        visual_engine: "siglip-768-wasm-cpu",
        mode: params.mode,
        catalog_mode: "real_kaggle_catalog",
        detected_label: top1?.labelTr ?? null,
        detected_in_catalog: top1?.inCatalog ?? false,
        empty_reason: top1
          ? `Görselde "${top1.labelTr}" algılandı ancak katalogda yeterince benzer ürün bulunamadı.`
          : "Bu görselle yeterince benzer ürün bulunamadı.",
        count: 0,
        results: [],
      };
    }

    const sliced = kept.slice(0, params.top_k ?? 12).map(({ item, score }, i) => ({
      ...item,
      score: Math.round(score * 1000000) / 1000000,
      rank: i + 1,
    }));

    return {
      latency_ms: Math.round((performance.now() - t0) * 100) / 100,
      backend: "siglip-wasm-cpu",
      visual_engine: "siglip-768-wasm-cpu",
      mode: params.mode,
      catalog_mode: "real_kaggle_catalog",
      detected_label: top1?.labelTr ?? null,
      detected_in_catalog: top1?.inCatalog ?? true,
      count: sliced.length,
      results: sliced,
    };
  }

  // Use genuine 768-dim Fine-Tuned Multi-Domain SigLIP neighbors for catalog visual search
  if (
    params.mode === "visual" &&
    params.sample_product_id &&
    SIGLIP_NEIGHBORS[params.sample_product_id]
  ) {
    const scored: ProductItem[] = [];
    for (const [nid, score] of SIGLIP_NEIGHBORS[params.sample_product_id]) {
      const idx = ID_TO_IDX[nid];
      if (idx === undefined) continue;
      const item = CATALOG_ITEMS[idx];
      if (params.domain && (item.domain || "Fashion").toLowerCase() !== params.domain.toLowerCase()) continue;
      if (params.gender && item.gender.toLowerCase() !== params.gender.toLowerCase()) continue;
      if (params.masterCategory && item.masterCategory.toLowerCase() !== params.masterCategory.toLowerCase()) continue;
      if (params.baseColour && item.baseColour.toLowerCase() !== params.baseColour.toLowerCase()) continue;
      scored.push({
        ...item,
        score: Math.round(score * 1000000) / 1000000,
        rank: scored.length + 1,
      });
      if (scored.length >= (params.top_k ?? 12)) break;
    }
    return {
      latency_ms: Math.round((performance.now() - t0) * 100) / 100,
      backend: "vector-js",
      visual_engine: "siglip-768-multidomain",
      mode: params.mode,
      catalog_mode: "real_kaggle_catalog",
      detected_colour: null,
      count: scored.length,
      results: scored,
    };
  }

  let imgVec: number[] | null = null;
  let detectedColour: string | null = null;

  if (params.sample_product_id && ID_TO_IDX[params.sample_product_id] !== undefined) {
    imgVec = CATALOG_VECS[ID_TO_IDX[params.sample_product_id]];
  } else if (params.image_base64) {
    const res = await encodeImageDataUrl(params.image_base64);
    imgVec = res.vec;
    detectedColour = res.colour;
  }

  const txtVec = params.query_text.trim() ? encodeTextVec(params.query_text) : null;
  let qVec: number[] | null = null;
  if (params.mode === "visual" && imgVec) {
    qVec = imgVec;
  } else if (params.mode === "text" && txtVec) {
    qVec = txtVec;
  } else if (imgVec && txtVec) {
    qVec = l2Normalize(imgVec.map((v, i) => params.alpha * v + (1 - params.alpha) * txtVec[i]));
  } else {
    qVec = imgVec ?? txtVec;
  }

  const hasQuery = Boolean(qVec);
  const candidates = CATALOG_ITEMS.map((item, idx) => ({
    item,
    score: qVec ? dot(qVec, CATALOG_VECS[idx]) : undefined,
  }))
    .filter(({ item }) => {
      if (params.domain && (item.domain || "Fashion").toLowerCase() !== params.domain.toLowerCase()) return false;
      if (params.gender && item.gender.toLowerCase() !== params.gender.toLowerCase()) return false;
      if (params.masterCategory && item.masterCategory.toLowerCase() !== params.masterCategory.toLowerCase()) return false;
      if (params.baseColour && item.baseColour.toLowerCase() !== params.baseColour.toLowerCase()) return false;
      return true;
    })
    .sort((a, b) => (hasQuery ? (b.score ?? 0) - (a.score ?? 0) : 0))
    .slice(0, params.top_k ?? 12);

  const nonZero = hasQuery ? candidates.filter(({ score }) => (score ?? 0) > 0.05) : candidates;
  const finalList = hasQuery && nonZero.length === 0 ? candidates.slice(0, 1) : nonZero;

  const scored = finalList.map(({ item, score }, i) => ({
    ...item,
    score: score !== undefined ? Math.round(score * 1000000) / 1000000 : undefined,
    rank: i + 1,
  }));

  return {
    latency_ms: Math.round((performance.now() - t0) * 100) / 100,
    backend: "vector-js",
    visual_engine: "semantic-vector",
    mode: params.mode,
    catalog_mode: "real_kaggle_catalog",
    detected_colour: detectedColour,
    count: scored.length,
    results: scored,
  };
}

export function runStaticMismatch(params: {
  sample_product_id: string;
  seller_title: string;
  seller_category: string;
  seller_colour: string;
}): MismatchResponse {
  const idx = ID_TO_IDX[params.sample_product_id] ?? 0;
  const product = CATALOG_ITEMS[idx];
  const imgVec = CATALOG_VECS[idx];

  const combined = [params.seller_title, params.seller_category, params.seller_colour]
    .filter((s) => s.trim().length > 0)
    .join(" ");
  const txtVec = encodeTextVec(combined);
  const rawCos = Math.min(Math.max(dot(imgVec, txtVec), 0), 1);

  const tokens = tokenize(combined);
  const actualDomain = (product.domain || "Fashion").toLowerCase();
  const actualColour = product.baseColour.toLowerCase();
  const actualCat = product.masterCategory.toLowerCase();
  const actualArt = product.articleType.toLowerCase();

  const mentionedColours = COLOURS.filter(
    (c) => tokens.has(c) || c.split(" ").every((p) => tokens.has(p))
  );
  let colourSignal = 0.72;
  let colourNote = "Başlıkta açık renk belirtilmemiş (nötr).";
  if (mentionedColours.length > 0) {
    if (mentionedColours.includes(actualColour) || actualColour.split(" ").some((p) => tokens.has(p))) {
      colourSignal = 0.96;
      colourNote = `Renk uyumlu: görsel ve satıcı bilgisi '${product.baseColour}'.`;
    } else {
      colourSignal = 0.14;
      colourNote = `Renk uyuşmazlığı: görsel '${product.baseColour}', satıcı '${mentionedColours.sort().join(", ")}'.`;
    }
  }

  const mentionedDomains = DOMAINS.filter(
    (d) => tokens.has(d) || d.replace(/&/g, " ").split(/\s+/).some((p) => p.length >= 4 && tokens.has(p))
  );
  const mentionedArts = ARTICLE_TYPES.filter(
    (a) => tokens.has(a) || a.replace(/&/g, " ").split(/\s+/).every((p) => tokens.has(p))
  );
  const conflictingDomains = mentionedDomains.filter((d) => d !== actualDomain);
  const conflictingArts = mentionedArts.filter((a) => a !== actualArt);

  let categorySignal = 0.55;
  let categoryNote = "Satıcı başlığında net ürün tipi saptanmadı.";
  if (mentionedArts.includes(actualArt) || actualArt.replace(/&/g, " ").split(/\s+/).every((p) => tokens.has(p))) {
    categorySignal = 0.95;
    categoryNote = `Ürün tipi uyumlu: '${product.articleType}' (${product.domain || "Fashion"}).`;
  } else if (conflictingDomains.length > 0 && !mentionedDomains.includes(actualDomain)) {
    categorySignal = 0.10;
    categoryNote = `Alan uyuşmazlığı: görsel '${product.domain || "Fashion"} / ${product.articleType}', satıcı '${conflictingDomains.sort().join(", ")}'.`;
  } else if (conflictingArts.length > 0) {
    categorySignal = 0.10;
    categoryNote = `Kategori uyuşmazlığı: görsel '${product.articleType}', satıcı '${conflictingArts.sort().join(", ")}'.`;
  } else if (tokens.has(actualCat) || actualCat.replace(/&/g, " ").split(/\s+/).some((p) => p.length >= 4 && tokens.has(p))) {
    categorySignal = 0.72;
    categoryNote = `Ana kategori uyumlu (${product.masterCategory}), alt tip farklı.`;
  } else if (mentionedDomains.includes(actualDomain)) {
    categorySignal = 0.78;
    categoryNote = `Alan uyumlu (${product.domain || "Fashion"}).`;
  } else {
    const actualTitleTokens = [...tokenize(product.title)].filter((t) => t.length >= 4);
    const overlap = actualTitleTokens.filter((t) => tokens.has(t));
    if (overlap.length >= 2) {
      categorySignal = 0.88;
      categoryNote = `Başlık anahtar kelimeleri '${product.articleType}' ürünüyle örtüşüyor.`;
    }
  }

  const score = Math.min(Math.max(0.5 * rawCos + 0.25 * categorySignal + 0.25 * colourSignal, 0), 1);
  const threshold = 0.55;
  let verdict: "MATCH" | "BORDERLINE" | "MISMATCH" = "MISMATCH";
  let summary = "Görsel ve satıcı başlığı/etiketi çelişiyor; ilan otomatik incelemeye alınmalı.";
  if (score >= 0.68 && colourSignal >= 0.4 && categorySignal >= 0.4) {
    verdict = "MATCH";
    summary = "Satıcı ilanı görselle yüksek doğrulukta örtüşüyor; yayına uygun.";
  } else if (score >= threshold) {
    verdict = "BORDERLINE";
    summary = "Kısmi uyum saptandı. Yayın öncesi insan kontrolü (moderasyon) önerilir.";
  }

  return {
    alignment_score: Math.round(score * 10000) / 10000,
    cosine_similarity: Math.round(rawCos * 10000) / 10000,
    threshold,
    verdict,
    summary,
    signals: {
      semantic: { score: Math.round(rawCos * 10000) / 10000, note: `Kosinüs benzerliği: ${rawCos.toFixed(2)}` },
      category: { score: Math.round(categorySignal * 10000) / 10000, note: categoryNote },
      colour: { score: Math.round(colourSignal * 10000) / 10000, note: colourNote },
    },
    product: {
      id: product.id,
      title: product.title,
      articleType: product.articleType,
      baseColour: product.baseColour,
    },
  };
}
