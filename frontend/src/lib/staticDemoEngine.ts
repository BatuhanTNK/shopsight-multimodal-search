import baselineMetrics from "../../../outputs/02_baseline_siglip_faiss/baseline_metrics.json";
import finetunedMetrics from "../../../outputs/03_finetune_siglip/finetuned_metrics.json";
import trainingHistory from "../../../outputs/03_finetune_siglip/training_history.json";
import type {
  HealthPayload,
  MetricsPayload,
  MismatchResponse,
  ProductItem,
  SearchMode,
  SearchResponse,
} from "../types";

const COLOUR_RGB: Record<string, [number, number, number]> = {
  Navy: [29, 45, 80],
  Black: [24, 24, 27],
  White: [242, 242, 240],
  Red: [185, 38, 46],
  Olive: [78, 97, 62],
  Beige: [214, 196, 168],
  Grey: [118, 122, 130],
  Blue: [47, 102, 179],
  Silver: [188, 194, 204],
  Brown: [122, 82, 54],
  Forest: [29, 115, 71],
  Burgundy: [112, 31, 48],
};

const CATEGORIES = ["Apparel", "Footwear", "Accessories"];
const ARTICLE_TYPES = [
  "Shirts",
  "Tshirts",
  "Jackets",
  "Dresses",
  "Jeans",
  "Sports Shoes",
  "Sneakers",
  "Watches",
  "Bags",
  "Sunglasses",
];
const COLOURS = Object.keys(COLOUR_RGB);
const GENDERS = ["Men", "Women", "Unisex"];
const USAGES = ["Casual", "Formal", "Sports", "Party"];

const SYNONYMS: Record<string, string> = {
  lacivert: "navy",
  mavi: "blue",
  siyah: "black",
  beyaz: "white",
  kırmızı: "red",
  kirmizi: "red",
  yeşil: "forest",
  yesil: "forest",
  haki: "olive",
  bej: "beige",
  krem: "beige",
  gri: "grey",
  gümüş: "silver",
  gumus: "silver",
  kahverengi: "brown",
  bordo: "burgundy",
  gömlek: "shirts",
  gomlek: "shirts",
  shirt: "shirts",
  tişört: "tshirts",
  tisort: "tshirts",
  tshirt: "tshirts",
  "t-shirt": "tshirts",
  ceket: "jackets",
  mont: "jackets",
  jacket: "jackets",
  elbise: "dresses",
  dress: "dresses",
  kot: "jeans",
  jean: "jeans",
  pantolon: "jeans",
  ayakkabı: "shoes",
  ayakkabi: "shoes",
  koşu: "sports",
  kosu: "sports",
  running: "sports",
  spor: "sports",
  sneaker: "sneakers",
  saat: "watches",
  watch: "watches",
  çanta: "bags",
  canta: "bags",
  bag: "bags",
  gözlük: "sunglasses",
  gozluk: "sunglasses",
  erkek: "men",
  kadın: "women",
  kadin: "women",
  günlük: "casual",
  gunluk: "casual",
  klasik: "formal",
  ofis: "formal",
  parti: "party",
  gece: "party",
};

const RAW_CATALOG: Omit<ProductItem, "image_url" | "score" | "rank">[] = [
  { id: "SS-101", title: "Men Navy Oxford Button-Down Shirt", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Shirts", baseColour: "Navy", usage: "Casual", season: "Summer" },
  { id: "SS-102", title: "Men White Crisp Linen Resort Shirt", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Shirts", baseColour: "White", usage: "Casual", season: "Summer" },
  { id: "SS-103", title: "Men Forest Overshirt Cotton Jacket", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Jackets", baseColour: "Forest", usage: "Casual", season: "Fall" },
  { id: "SS-104", title: "Men Black Essential Heavyweight Tee", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Tshirts", baseColour: "Black", usage: "Casual", season: "Summer" },
  { id: "SS-105", title: "Men Grey Technical Running Tee", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Tshirts", baseColour: "Grey", usage: "Sports", season: "Summer" },
  { id: "SS-106", title: "Men Blue Raw Selvedge Slim Jeans", gender: "Men", masterCategory: "Apparel", subCategory: "Bottomwear", articleType: "Jeans", baseColour: "Blue", usage: "Casual", season: "Fall" },
  { id: "SS-107", title: "Men Olive Utility Field Jacket", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Jackets", baseColour: "Olive", usage: "Casual", season: "Winter" },
  { id: "SS-108", title: "Men Beige Tailored Formal Shirt", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Shirts", baseColour: "Beige", usage: "Formal", season: "Spring" },
  { id: "SS-201", title: "Women Red Pleated Midi Satin Dress", gender: "Women", masterCategory: "Apparel", subCategory: "Dress", articleType: "Dresses", baseColour: "Red", usage: "Party", season: "Fall" },
  { id: "SS-202", title: "Women Black Minimalist Column Dress", gender: "Women", masterCategory: "Apparel", subCategory: "Dress", articleType: "Dresses", baseColour: "Black", usage: "Formal", season: "Winter" },
  { id: "SS-203", title: "Women Forest Wrap Knit Dress", gender: "Women", masterCategory: "Apparel", subCategory: "Dress", articleType: "Dresses", baseColour: "Forest", usage: "Casual", season: "Fall" },
  { id: "SS-204", title: "Women Blue Vintage Straight Jeans", gender: "Women", masterCategory: "Apparel", subCategory: "Bottomwear", articleType: "Jeans", baseColour: "Blue", usage: "Casual", season: "Spring" },
  { id: "SS-205", title: "Women White Relaxed Poplin Shirt", gender: "Women", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Shirts", baseColour: "White", usage: "Formal", season: "Spring" },
  { id: "SS-206", title: "Women Burgundy Cropped Wool Jacket", gender: "Women", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Jackets", baseColour: "Burgundy", usage: "Party", season: "Winter" },
  { id: "SS-301", title: "Unisex Black Carbon Running Shoes", gender: "Unisex", masterCategory: "Footwear", subCategory: "Shoes", articleType: "Sports Shoes", baseColour: "Black", usage: "Sports", season: "Summer" },
  { id: "SS-302", title: "Unisex White Leather Court Sneakers", gender: "Unisex", masterCategory: "Footwear", subCategory: "Shoes", articleType: "Sneakers", baseColour: "White", usage: "Casual", season: "Spring" },
  { id: "SS-303", title: "Men Navy Mesh Trail Running Shoes", gender: "Men", masterCategory: "Footwear", subCategory: "Shoes", articleType: "Sports Shoes", baseColour: "Navy", usage: "Sports", season: "Fall" },
  { id: "SS-304", title: "Women Beige Suede Retro Sneakers", gender: "Women", masterCategory: "Footwear", subCategory: "Shoes", articleType: "Sneakers", baseColour: "Beige", usage: "Casual", season: "Spring" },
  { id: "SS-305", title: "Men Red Sprint Knit Sports Shoes", gender: "Men", masterCategory: "Footwear", subCategory: "Shoes", articleType: "Sports Shoes", baseColour: "Red", usage: "Sports", season: "Summer" },
  { id: "SS-401", title: "Unisex Silver Steel Chronograph Watch", gender: "Unisex", masterCategory: "Accessories", subCategory: "Watches", articleType: "Watches", baseColour: "Silver", usage: "Formal", season: "Fall" },
  { id: "SS-402", title: "Men Black Matte Minimal Analog Watch", gender: "Men", masterCategory: "Accessories", subCategory: "Watches", articleType: "Watches", baseColour: "Black", usage: "Formal", season: "Winter" },
  { id: "SS-403", title: "Women Brown Saddle Leather Crossbody Bag", gender: "Women", masterCategory: "Accessories", subCategory: "Bags", articleType: "Bags", baseColour: "Brown", usage: "Casual", season: "Fall" },
  { id: "SS-404", title: "Unisex Olive Canvas Weekend Tote Bag", gender: "Unisex", masterCategory: "Accessories", subCategory: "Bags", articleType: "Bags", baseColour: "Olive", usage: "Casual", season: "Summer" },
  { id: "SS-405", title: "Unisex Black Acetate Polarized Sunglasses", gender: "Unisex", masterCategory: "Accessories", subCategory: "Eyewear", articleType: "Sunglasses", baseColour: "Black", usage: "Casual", season: "Summer" },
];

function makeStudioSvg(item: Omit<ProductItem, "image_url" | "score" | "rank">): string {
  const [r, g, b] = COLOUR_RGB[item.baseColour] ?? [60, 65, 72];
  const fill = `rgb(${r},${g},${b})`;
  const isLight = 0.299 * r + 0.587 * g + 0.114 * b > 190;
  const stroke = isLight ? "#18181b" : "rgba(255,255,255,0.22)";
  const accent = isLight ? "rgba(0,0,0,0.08)" : "rgba(255,255,255,0.16)";
  const bg1 = isLight ? "#e9e9e5" : "#f4f4f2";
  const bg2 = isLight ? "#deded8" : "#ebebe7";
  const art = item.articleType;

  let shape = "";
  if (art === "Shirts" || art === "Jackets") {
    shape = `<path d="M110 78 L142 64 L160 80 L178 64 L210 78 L250 112 L226 146 L204 128 L204 252 L116 252 L116 128 L94 146 L70 112 Z" fill="${fill}" stroke="${stroke}" stroke-width="2.5" stroke-linejoin="round"/><path d="M142 64 L160 100 L178 64" fill="none" stroke="${stroke}" stroke-width="2.2"/><line x1="160" y1="100" x2="160" y2="250" stroke="${accent}" stroke-width="2"/><circle cx="160" cy="132" r="2.8" fill="${stroke}" opacity="0.45"/><circle cx="160" cy="166" r="2.8" fill="${stroke}" opacity="0.45"/><circle cx="160" cy="200" r="2.8" fill="${stroke}" opacity="0.45"/>`;
  } else if (art === "Tshirts") {
    shape = `<path d="M112 76 L138 66 Q160 86 182 66 L208 76 L248 118 L220 144 L202 124 L202 250 L118 250 L118 124 L100 144 L72 118 Z" fill="${fill}" stroke="${stroke}" stroke-width="2.5" stroke-linejoin="round"/><path d="M138 66 Q160 92 182 66" fill="none" stroke="${accent}" stroke-width="3"/>`;
  } else if (art === "Dresses") {
    shape = `<path d="M134 62 L148 62 L160 86 L172 62 L186 62 L192 114 L182 146 L230 258 L90 258 L138 146 L128 114 Z" fill="${fill}" stroke="${stroke}" stroke-width="2.5" stroke-linejoin="round"/><line x1="134" y1="146" x2="186" y2="146" stroke="${accent}" stroke-width="3"/>`;
  } else if (art === "Jeans") {
    shape = `<path d="M116 68 L204 68 L216 258 L172 258 L160 152 L148 258 L104 258 Z" fill="${fill}" stroke="${stroke}" stroke-width="2.5" stroke-linejoin="round"/><line x1="116" y1="90" x2="204" y2="90" stroke="${accent}" stroke-width="2.5"/><line x1="160" y1="68" x2="160" y2="112" stroke="${accent}" stroke-width="2"/>`;
  } else if (art === "Sports Shoes" || art === "Sneakers") {
    shape = `<path d="M68 198 Q78 134 128 126 L160 162 Q204 166 246 184 Q264 192 258 214 L70 214 Z" fill="${fill}" stroke="${stroke}" stroke-width="2.5" stroke-linejoin="round"/><rect x="64" y="210" width="196" height="18" rx="9" fill="#ffffff" stroke="#18181b" stroke-width="2"/><path d="M132 148 L158 176 M148 142 L172 168" stroke="${accent}" stroke-width="3" stroke-linecap="round"/><path d="M98 188 L174 188" stroke="${accent}" stroke-width="4" stroke-linecap="round"/>`;
  } else if (art === "Watches") {
    shape = `<rect x="138" y="48" width="44" height="224" rx="12" fill="${fill}" stroke="${stroke}" stroke-width="2.5"/><circle cx="160" cy="160" r="54" fill="${fill}" stroke="${stroke}" stroke-width="3"/><circle cx="160" cy="160" r="42" fill="#fbfbfa" stroke="#27272a" stroke-width="1.5"/><line x1="160" y1="160" x2="160" y2="132" stroke="#18181b" stroke-width="3" stroke-linecap="round"/><line x1="160" y1="160" x2="184" y2="166" stroke="#1d7347" stroke-width="2.5" stroke-linecap="round"/><circle cx="160" cy="160" r="4" fill="#18181b"/>`;
  } else if (art === "Bags") {
    shape = `<path d="M126 116 C126 68 194 68 194 116" fill="none" stroke="${stroke}" stroke-width="6" stroke-linecap="round"/><rect x="92" y="114" width="136" height="132" rx="18" fill="${fill}" stroke="${stroke}" stroke-width="2.5"/><path d="M92 152 Q160 184 228 152" fill="none" stroke="${accent}" stroke-width="3"/><circle cx="160" cy="168" r="6" fill="#d4af37" opacity="0.85"/>`;
  } else {
    shape = `<line x1="60" y1="158" x2="260" y2="158" stroke="${stroke}" stroke-width="6" stroke-linecap="round"/><rect x="68" y="142" width="76" height="52" rx="18" fill="${fill}" stroke="${stroke}" stroke-width="3.5"/><rect x="176" y="142" width="76" height="52" rx="18" fill="${fill}" stroke="${stroke}" stroke-width="3.5"/><path d="M144 156 Q160 144 176 156" fill="none" stroke="${stroke}" stroke-width="4"/><line x1="84" y1="154" x2="108" y2="182" stroke="rgba(255,255,255,0.28)" stroke-width="4" stroke-linecap="round"/><line x1="192" y1="154" x2="216" y2="182" stroke="rgba(255,255,255,0.28)" stroke-width="4" stroke-linecap="round"/>`;
  }

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="${bg1}"/><stop offset="100%" stop-color="${bg2}"/></linearGradient></defs><rect width="320" height="320" rx="20" fill="url(#bg)"/><ellipse cx="160" cy="274" rx="84" ry="12" fill="rgba(0,0,0,0.08)"/>${shape}<text x="20" y="34" font-family="Inter,system-ui,sans-serif" font-size="10" font-weight="600" letter-spacing="1.8" fill="rgba(24,24,27,0.42)">${item.id}</text></svg>`;
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
}

const DIM_KEYS: string[] = [
  ...CATEGORIES.map((c) => `cat:${c.toLowerCase()}`),
  ...ARTICLE_TYPES.map((a) => `art:${a.toLowerCase()}`),
  ...COLOURS.map((c) => `col:${c.toLowerCase()}`),
  ...GENDERS.map((g) => `gen:${g.toLowerCase()}`),
  ...USAGES.map((u) => `use:${u.toLowerCase()}`),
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

function normalizeTokens(text: string): Set<string> {
  const cleaned = text.toLowerCase().replace(/[^a-z0-9çğıöşü\- ]/g, " ");
  const out = new Set<string>();
  for (const tok of cleaned.split(/\s+/).filter(Boolean)) {
    out.add(tok);
    if (SYNONYMS[tok]) out.add(SYNONYMS[tok]);
    if (tok.endsWith("s") && tok.length > 3) out.add(tok.slice(0, -1));
  }
  return out;
}

function encodeProductVec(item: Omit<ProductItem, "image_url" | "score" | "rank">): number[] {
  const vec = new Array(DIM_KEYS.length).fill(0);
  vec[DIM_INDEX[`cat:${item.masterCategory.toLowerCase()}`]] = 1.6;
  vec[DIM_INDEX[`art:${item.articleType.toLowerCase()}`]] = 2.4;
  vec[DIM_INDEX[`col:${item.baseColour.toLowerCase()}`]] = 2.2;
  vec[DIM_INDEX[`gen:${item.gender.toLowerCase()}`]] = 0.8;
  vec[DIM_INDEX[`use:${item.usage.toLowerCase()}`]] = 0.9;
  const [r, g, b] = COLOUR_RGB[item.baseColour] ?? [128, 128, 128];
  vec[DIM_INDEX["rgb:r"]] = r / 255;
  vec[DIM_INDEX["rgb:g"]] = g / 255;
  vec[DIM_INDEX["rgb:b"]] = b / 255;
  return l2Normalize(vec);
}

function encodeTextVec(text: string): number[] {
  const tokens = normalizeTokens(text);
  const vec = new Array(DIM_KEYS.length).fill(0);
  for (const cat of CATEGORIES) {
    if (tokens.has(cat.toLowerCase()) || (cat === "Footwear" && tokens.has("shoes"))) {
      vec[DIM_INDEX[`cat:${cat.toLowerCase()}`]] = 1.4;
    }
  }
  for (const art of ARTICLE_TYPES) {
    const low = art.toLowerCase();
    if (tokens.has(low) || low.split(" ").some((part) => tokens.has(part))) {
      vec[DIM_INDEX[`art:${low}`]] = 2.5;
      if (["Shirts", "Tshirts", "Jackets", "Dresses", "Jeans"].includes(art)) {
        vec[DIM_INDEX["cat:apparel"]] = Math.max(vec[DIM_INDEX["cat:apparel"]], 1.1);
      } else if (["Sports Shoes", "Sneakers"].includes(art)) {
        vec[DIM_INDEX["cat:footwear"]] = Math.max(vec[DIM_INDEX["cat:footwear"]], 1.1);
      } else {
        vec[DIM_INDEX["cat:accessories"]] = Math.max(vec[DIM_INDEX["cat:accessories"]], 1.1);
      }
    }
  }
  for (const [col, [r, g, b]] of Object.entries(COLOUR_RGB)) {
    if (tokens.has(col.toLowerCase())) {
      vec[DIM_INDEX[`col:${col.toLowerCase()}`]] = 2.3;
      vec[DIM_INDEX["rgb:r"]] = r / 255;
      vec[DIM_INDEX["rgb:g"]] = g / 255;
      vec[DIM_INDEX["rgb:b"]] = b / 255;
    }
  }
  for (const gen of GENDERS) {
    if (tokens.has(gen.toLowerCase())) vec[DIM_INDEX[`gen:${gen.toLowerCase()}`]] = 0.85;
  }
  for (const use of USAGES) {
    if (tokens.has(use.toLowerCase())) vec[DIM_INDEX[`use:${use.toLowerCase()}`]] = 0.95;
  }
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
          if (avg < 245) {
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

      let bestCol = "Grey";
      let bestDist = Infinity;
      for (const [col, [tr, tg, tb]] of Object.entries(COLOUR_RGB)) {
        const d = Math.hypot(meanR - tr, meanG - tg, meanB - tb);
        if (d < bestDist) {
          bestDist = d;
          bestCol = col;
        }
      }
      const vec = new Array(DIM_KEYS.length).fill(0);
      vec[DIM_INDEX[`col:${bestCol.toLowerCase()}`]] = 2.2;
      vec[DIM_INDEX["rgb:r"]] = meanR / 255;
      vec[DIM_INDEX["rgb:g"]] = meanG / 255;
      vec[DIM_INDEX["rgb:b"]] = meanB / 255;
      resolve({ vec: l2Normalize(vec), colour: bestCol });
    };
    img.onerror = () => resolve({ vec: encodeTextVec("grey"), colour: "Grey" });
    img.src = dataUrl;
  });
}

const CATALOG_ITEMS: ProductItem[] = RAW_CATALOG.map((item) => ({
  ...item,
  productDisplayName: item.title,
  image_url: makeStudioSvg(item),
}));
const CATALOG_VECS: number[][] = RAW_CATALOG.map(encodeProductVec);
const ID_TO_IDX: Record<string, number> = Object.fromEntries(
  CATALOG_ITEMS.map((item, idx) => [item.id, idx])
);

export function getStaticHealth(): HealthPayload {
  return {
    status: "ok",
    mode: "static_studio",
    backend: "vector-js",
    catalog_size: CATALOG_ITEMS.length,
    has_baseline_metrics: true,
    has_finetuned_metrics: true,
    model_name: "google/siglip-base-patch16-224",
  };
}

export function getStaticCatalog() {
  return {
    mode: "static_studio",
    total: CATALOG_ITEMS.length,
    items: CATALOG_ITEMS,
    filters: {
      genders: [...new Set(CATALOG_ITEMS.map((i) => i.gender))].sort(),
      categories: [...new Set(CATALOG_ITEMS.map((i) => i.masterCategory))].sort(),
      colours: [...new Set(CATALOG_ITEMS.map((i) => i.baseColour))].sort(),
    },
  };
}

export function getStaticMetrics(): MetricsPayload {
  return {
    is_preview: false,
    mode: "static_studio",
    baseline: baselineMetrics as MetricsPayload["baseline"],
    finetuned: finetunedMetrics as MetricsPayload["finetuned"],
    training_history: trainingHistory as MetricsPayload["training_history"],
  };
}

export async function runStaticSearch(params: {
  query_text: string;
  sample_product_id?: string | null;
  image_base64?: string | null;
  mode: SearchMode;
  alpha: number;
  top_k?: number;
  gender?: string | null;
  masterCategory?: string | null;
  baseColour?: string | null;
}): Promise<SearchResponse> {
  const t0 = performance.now();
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

  const scored = CATALOG_ITEMS.map((item, idx) => ({
    item,
    score: qVec ? dot(qVec, CATALOG_VECS[idx]) : 1.0,
  }))
    .filter(({ item }) => {
      if (params.gender && item.gender.toLowerCase() !== params.gender.toLowerCase()) return false;
      if (params.masterCategory && item.masterCategory.toLowerCase() !== params.masterCategory.toLowerCase()) return false;
      if (params.baseColour && item.baseColour.toLowerCase() !== params.baseColour.toLowerCase()) return false;
      return true;
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, params.top_k ?? 8)
    .map(({ item, score }, i) => ({
      ...item,
      score: Math.round(score * 1000000) / 1000000,
      rank: i + 1,
    }));

  return {
    latency_ms: Math.round((performance.now() - t0) * 100) / 100,
    backend: "vector-js",
    mode: params.mode,
    catalog_mode: "static_studio",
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

  const tokens = normalizeTokens(combined);
  const actualColour = product.baseColour.toLowerCase();
  const actualCat = product.masterCategory.toLowerCase();
  const actualArt = product.articleType.toLowerCase();

  const mentionedColours = COLOURS.map((c) => c.toLowerCase()).filter((c) => tokens.has(c));
  let colourSignal = 0.65;
  let colourNote = "Başlıkta açık renk belirtilmemiş (nötr).";
  if (mentionedColours.length > 0) {
    if (mentionedColours.includes(actualColour)) {
      colourSignal = 0.96;
      colourNote = `Renk uyumlu: görsel ve satıcı bilgisi '${actualColour}'.`;
    } else {
      colourSignal = 0.14;
      colourNote = `Renk uyuşmazlığı: görsel '${actualColour}', satıcı '${mentionedColours.sort().join(", ")}'.`;
    }
  }

  const mentionedArts = ARTICLE_TYPES.map((a) => a.toLowerCase()).filter(
    (a) => tokens.has(a) || a.split(" ").some((p) => tokens.has(p))
  );
  let categorySignal = 0.6;
  let categoryNote = "Satıcı başlığında net ürün tipi saptanmadı.";
  if (mentionedArts.includes(actualArt)) {
    categorySignal = 0.95;
    categoryNote = `Ürün tipi uyumlu: '${product.articleType}'.`;
  } else if (tokens.has(actualCat)) {
    categorySignal = 0.72;
    categoryNote = `Ana kategori uyumlu (${product.masterCategory}), alt tip farklı.`;
  } else if (mentionedArts.length > 0) {
    categorySignal = 0.12;
    categoryNote = `Kategori uyuşmazlığı: görsel '${product.articleType}', satıcı '${mentionedArts.sort().join(", ")}'.`;
  }

  const score = Math.min(Math.max(0.5 * rawCos + 0.25 * categorySignal + 0.25 * colourSignal, 0), 1);
  const threshold = 0.55;
  let verdict: "MATCH" | "BORDERLINE" | "MISMATCH" = "MISMATCH";
  let summary = "Görsel ve satıcı başlığı/etiketi çelişiyor; ilan otomatik incelemeye alınmalı.";
  if (score >= 0.7 && colourSignal >= 0.4 && categorySignal >= 0.4) {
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
