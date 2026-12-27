import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  BarChart3,
  Moon,
  Search,
  ShieldCheck,
  Sparkles,
  Sun,
  Zap,
} from "lucide-react";
import { LiquidMultimodalInput, type AttachedMedia } from "./components/ui/LiquidMultimodalInput";
import { MismatchGauge } from "./components/ui/MismatchGauge";
import { BenchmarkBento } from "./components/ui/BenchmarkBento";
import { ProductCard } from "./components/ProductCard";
import { cn } from "./lib/utils";
import {
  getStaticCatalog,
  getStaticHealth,
  getStaticMetrics,
  runStaticMismatch,
  runStaticSearch,
} from "./lib/staticDemoEngine";
import type {
  HealthPayload,
  MetricsPayload,
  MismatchResponse,
  ProductItem,
  SearchMode,
  SearchResponse,
} from "./types";

const IS_STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === "true";

type TabId = "search" | "mismatch" | "benchmark";

const PRESET_QUERIES = [
  "lacivert erkek gömlek",
  "nike siyah spor ayakkabı",
  "kırmızı kadın elbise",
  "gümüş analog saat",
  "kahverengi deri çanta",
  "güneş gözlüğü",
];

export default function App() {
  const [darkMode, setDarkMode] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>("search");

  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [catalog, setCatalog] = useState<ProductItem[]>([]);
  const [filtersMeta, setFiltersMeta] = useState<{
    genders: string[];
    categories: string[];
    colours: string[];
  }>({ genders: [], categories: [], colours: [] });

  // Search state (start empty to display 12 diverse categories across the full catalog)
  const [queryText, setQueryText] = useState("");
  const [searchMode, setSearchMode] = useState<SearchMode>("hybrid");
  const [alpha, setAlpha] = useState(0.6);
  const [attachment, setAttachment] = useState<AttachedMedia | null>(null);
  const [filterGender, setFilterGender] = useState("");
  const [filterCategory, setFilterCategory] = useState("");
  const [filterColour, setFilterColour] = useState("");
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  // Mismatch state (initialized dynamically from real Kaggle catalog once loaded)
  const [selectedProductId, setSelectedProductId] = useState<string>("");
  const [sellerTitle, setSellerTitle] = useState("Red Leather Women Running Shoes");
  const [sellerCategory, setSellerCategory] = useState("Sports Shoes");
  const [sellerColour, setSellerColour] = useState("Red");
  const [mismatchResult, setMismatchResult] = useState<MismatchResponse | null>(null);
  const [mismatchLoading, setMismatchLoading] = useState(false);

  // Metrics state
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  useEffect(() => {
    async function bootstrap() {
      if (IS_STATIC_DEMO) {
        setHealth(getStaticHealth());
        const catData = getStaticCatalog();
        setCatalog(catData.items);
        setFiltersMeta(catData.filters);
        if (catData.items.length > 0) setSelectedProductId(catData.items[0].id);
        setMetrics(getStaticMetrics());
        return;
      }
      try {
        const [hRes, cRes, mRes] = await Promise.all([
          fetch("/api/health"),
          fetch("/api/catalog"),
          fetch("/api/metrics"),
        ]);
        if (hRes.ok) setHealth(await hRes.json());
        if (cRes.ok) {
          const catData = await cRes.json();
          const items = catData.items ?? [];
          setCatalog(items);
          if (items.length > 0) setSelectedProductId(items[0].id);
          if (catData.filters) setFiltersMeta(catData.filters);
        }
        if (mRes.ok) setMetrics(await mRes.json());
      } catch (err) {
        console.error("Bootstrap failed:", err);
      }
    }
    bootstrap();
    runSearch({ queryTextOverride: "", modeOverride: "hybrid", attachmentOverride: null });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function runSearch(overrides?: {
    queryTextOverride?: string;
    modeOverride?: SearchMode;
    attachmentOverride?: AttachedMedia | null;
    genderOverride?: string;
    categoryOverride?: string;
    colourOverride?: string;
  }) {
    setSearchLoading(true);
    setSearchError(null);
    const q = overrides?.queryTextOverride ?? queryText;
    const m = overrides?.modeOverride ?? searchMode;
    const att = overrides?.attachmentOverride !== undefined ? overrides.attachmentOverride : attachment;
    const g = overrides?.genderOverride ?? filterGender;
    const cat = overrides?.categoryOverride ?? filterCategory;
    const col = overrides?.colourOverride ?? filterColour;

    const effectiveMode: SearchMode =
      m === "visual" && !att ? "text" : m === "text" && !q.trim() && att ? "visual" : m;

    if (IS_STATIC_DEMO) {
      try {
        const data = await runStaticSearch({
          query_text: q,
          sample_product_id: att?.sampleProductId ?? null,
          image_base64: att?.imageBase64 ?? null,
          mode: effectiveMode,
          alpha,
          top_k: 12,
          gender: g || null,
          masterCategory: cat || null,
          baseColour: col || null,
        });
        setSearchResult(data);
      } catch (err) {
        setSearchError(err instanceof Error ? err.message : "Beklenmeyen hata");
      } finally {
        setSearchLoading(false);
      }
      return;
    }

    try {
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query_text: q,
          sample_product_id: att?.sampleProductId ?? null,
          image_base64: att?.imageBase64 ?? null,
          mode: effectiveMode,
          alpha,
          top_k: 12,
          gender: g || null,
          masterCategory: cat || null,
          baseColour: col || null,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Arama hatası" }));
        throw new Error(err.detail || "Arama isteği başarısız.");
      }
      setSearchResult(await res.json());
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : "Beklenmeyen hata");
    } finally {
      setSearchLoading(false);
    }
  }

  async function runMismatch(overrides?: {
    productId?: string;
    title?: string;
    category?: string;
    colour?: string;
  }) {
    setMismatchLoading(true);
    if (IS_STATIC_DEMO) {
      setMismatchResult(
        runStaticMismatch({
          sample_product_id: overrides?.productId ?? selectedProductId,
          seller_title: overrides?.title ?? sellerTitle,
          seller_category: overrides?.category ?? sellerCategory,
          seller_colour: overrides?.colour ?? sellerColour,
        })
      );
      setMismatchLoading(false);
      return;
    }
    try {
      const res = await fetch("/api/mismatch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_product_id: overrides?.productId ?? selectedProductId,
          seller_title: overrides?.title ?? sellerTitle,
          seller_category: overrides?.category ?? sellerCategory,
          seller_colour: overrides?.colour ?? sellerColour,
        }),
      });
      if (res.ok) setMismatchResult(await res.json());
    } finally {
      setMismatchLoading(false);
    }
  }

  const handleFindSimilar = (item: ProductItem) => {
    const newAtt: AttachedMedia = {
      label: item.title,
      previewUrl: item.image_url,
      sampleProductId: item.id,
    };
    setAttachment(newAtt);
    setSearchMode("visual");
    setQueryText("");
    setActiveTab("search");
    runSearch({ queryTextOverride: "", modeOverride: "visual", attachmentOverride: newAtt });
  };

  const handleSendToAudit = (item: ProductItem) => {
    setSelectedProductId(item.id);
    setSellerTitle(item.title);
    setSellerCategory(item.articleType);
    setSellerColour(item.baseColour);
    setActiveTab("mismatch");
    runMismatch({
      productId: item.id,
      title: item.title,
      category: item.articleType,
      colour: item.baseColour,
    });
  };

  const selectedProduct = catalog.find((p) => p.id === selectedProductId) ?? catalog[0];

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: "search", label: "Multimodal Arama", icon: <Search className="h-4 w-4" /> },
    { id: "mismatch", label: "Uyumsuzluk Denetimi", icon: <ShieldCheck className="h-4 w-4" /> },
    { id: "benchmark", label: "Benchmark Lab", icon: <BarChart3 className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-[#f7f8f8] text-zinc-900 transition-colors dark:bg-[#0c0d0e] dark:text-zinc-100">
      {/* Crisp Editorial Top Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-200/80 bg-[#f7f8f8]/85 backdrop-blur-lg dark:border-zinc-800/80 dark:bg-[#0c0d0e]/85">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-2xl bg-[#1d7347] text-white shadow-sm shadow-[#1d7347]/25">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-display text-base font-extrabold tracking-tight">
                  ShopSight
                </span>
                <span className="rounded-full border border-zinc-200 bg-white px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-zinc-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400">
                  SigLIP · FAISS
                </span>
              </div>
              <p className="hidden text-[11px] text-zinc-500 dark:text-zinc-400 sm:block">
                Multimodal E-Ticaret Arama &amp; Uyumsuzluk Denetimi
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={cn(
                "hidden items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold sm:inline-flex",
                health?.mode === "real_kaggle_catalog" || health?.mode === "live_kaggle"
                  ? "border-[#cce5d7] bg-[#eef7f2] text-[#175c39] dark:border-[#1f4732] dark:bg-[#13261c] dark:text-[#6fe0a4]"
                  : "border-zinc-200 bg-white text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
              )}
            >
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  health?.mode === "real_kaggle_catalog" || health?.mode === "live_kaggle"
                    ? "bg-[#1d7347]"
                    : "bg-amber-500"
                )}
              />
              {health?.catalog_size ? `${health.catalog_size} Gerçek Kaggle Ürünü` : "Yükleniyor..."}
            </span>

            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label="Tema değiştir"
              className="flex h-9 w-9 items-center justify-center rounded-full border border-zinc-200 bg-white text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 pb-16 pt-8 sm:px-6">
        {/* Editorial Hero */}
        <section className="text-center">
          <p className="text-[11px] font-semibold uppercase tracking-[0.22em] text-[#1d7347] dark:text-[#5ad494]">
            Portfolio Lab · Visual Search &amp; Quality Audit
          </p>
          <h1 className="mx-auto mt-2.5 max-w-2xl font-display text-3xl font-extrabold tracking-tight text-zinc-900 dark:text-white sm:text-4xl">
            Fotoğrafla veya doğal dille ara, uyumsuz ilanları yakala.
          </h1>
          <p className="mx-auto mt-2.5 max-w-xl text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
            Kaggle T4 x2 GPU üzerinde SigLIP + Contrastive Fine-Tuning ve FAISS vektör indeksi ile
            uçtan uca e-ticaret arama motoru.
          </p>

          {/* Segmented top navigation */}
          <div className="mt-6 inline-flex flex-wrap items-center justify-center gap-1 rounded-full border border-zinc-200/90 bg-white p-1 shadow-sm dark:border-zinc-800 dark:bg-[#141618]">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  setActiveTab(tab.id);
                  if (tab.id === "mismatch" && !mismatchResult) runMismatch();
                }}
                className={cn(
                  "inline-flex items-center gap-2 rounded-full px-4 py-2 text-xs font-semibold transition-all",
                  activeTab === tab.id
                    ? "bg-zinc-900 text-white shadow-sm dark:bg-white dark:text-zinc-900"
                    : "text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                )}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            ))}
          </div>
        </section>

        {/* Active Panel */}
        <div className="mt-8">
          {activeTab === "search" && (
            <motion.div
              key="search"
              initial={{ opacity: 0.92, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.16, ease: "easeOut" }}
              className="space-y-6"
            >
                {/* 21st.dev Liquid Multimodal Composer */}
                <div className="mx-auto max-w-3xl">
                  <LiquidMultimodalInput
                    queryText={queryText}
                    onQueryTextChange={setQueryText}
                    mode={searchMode}
                    onModeChange={setSearchMode}
                    alpha={alpha}
                    onAlphaChange={setAlpha}
                    attachment={attachment}
                    onAttachmentChange={setAttachment}
                    onSubmit={() => runSearch()}
                    loading={searchLoading}
                  />

                  {/* Preset query pills */}
                  <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setQueryText("");
                        setAttachment(null);
                        setSearchMode("hybrid");
                        setFilterGender("");
                        setFilterCategory("");
                        setFilterColour("");
                        runSearch({
                          queryTextOverride: "",
                          modeOverride: "hybrid",
                          attachmentOverride: null,
                          genderOverride: "",
                          categoryOverride: "",
                          colourOverride: "",
                        });
                      }}
                      className="rounded-full border border-[#1d7347]/40 bg-[#eef7f2] px-3 py-1 text-[11px] font-semibold text-[#175c39] transition hover:bg-[#d6ede0] dark:border-[#2a9d63]/50 dark:bg-[#13261c] dark:text-[#6fe0a4]"
                    >
                      Tüm Vitrin (12 Kategori)
                    </button>
                    {PRESET_QUERIES.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => {
                          setQueryText(q);
                          setAttachment(null);
                          setSearchMode("text");
                          runSearch({
                            queryTextOverride: q,
                            modeOverride: "text",
                            attachmentOverride: null,
                          });
                        }}
                        className="rounded-full border border-zinc-200/80 bg-white px-3 py-1 text-[11px] font-medium text-zinc-600 transition hover:border-[#1d7347]/50 hover:text-[#1d7347] dark:border-zinc-800 dark:bg-[#141618] dark:text-zinc-300 dark:hover:border-[#5ad494]/50 dark:hover:text-[#5ad494]"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Filter & latency toolbar */}
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-200/80 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-[#141618]">
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      aria-label="Cinsiyet filtresi"
                      value={filterGender}
                      onChange={(e) => {
                        setFilterGender(e.target.value);
                        runSearch({ genderOverride: e.target.value });
                      }}
                      className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-700 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                    >
                      <option value="">Tüm Cinsiyetler</option>
                      {filtersMeta.genders.map((g) => (
                        <option key={g} value={g}>
                          {g}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label="Kategori filtresi"
                      value={filterCategory}
                      onChange={(e) => {
                        setFilterCategory(e.target.value);
                        runSearch({ categoryOverride: e.target.value });
                      }}
                      className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-700 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                    >
                      <option value="">Tüm Kategoriler</option>
                      {filtersMeta.categories.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label="Renk filtresi"
                      value={filterColour}
                      onChange={(e) => {
                        setFilterColour(e.target.value);
                        runSearch({ colourOverride: e.target.value });
                      }}
                      className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-700 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                    >
                      <option value="">Tüm Renkler</option>
                      {filtersMeta.colours.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
                    <Zap className="h-3.5 w-3.5 text-[#1d7347]" />
                    <span className="tabular-nums">
                      {searchResult ? `${searchResult.latency_ms} ms` : "—"} ·{" "}
                      {searchResult?.backend?.toUpperCase() ?? "VECTOR"} ·{" "}
                      {searchResult?.count ?? 0} sonuç
                    </span>
                  </div>
                </div>

                {searchError && (
                  <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
                    {searchError}
                  </div>
                )}

                {/* Results grid */}
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  {(searchResult?.results ?? []).map((item) => (
                    <ProductCard
                      key={item.id}
                      item={item}
                      onFindSimilar={handleFindSimilar}
                      onAuditMismatch={handleSendToAudit}
                    />
                  ))}
                </div>
              </motion.div>
            )}

            {activeTab === "mismatch" && (
              <motion.div
                key="mismatch"
                initial={{ opacity: 0.92, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.16, ease: "easeOut" }}
                className="space-y-5"
              >
                <div className="grid gap-5 lg:grid-cols-12">
                  {/* Left: Product photo picker + seller metadata form */}
                  <div className="rounded-3xl border border-zinc-200/90 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-5">
                    <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-zinc-400">
                      İlan Kalite Kontrolü
                    </p>
                    <h2 className="mt-1 font-display text-lg font-bold text-zinc-900 dark:text-white">
                      Görsel – Başlık Çelişki Testi
                    </h2>

                    {selectedProduct && (
                      <div className="mt-4 flex items-center gap-3.5 rounded-2xl border border-zinc-200/80 bg-[#f7f8f8] p-3 dark:border-zinc-800 dark:bg-zinc-900/70">
                        <img
                          src={selectedProduct.image_url}
                          alt={selectedProduct.title}
                          className="h-20 w-20 rounded-xl object-cover"
                        />
                        <div className="min-w-0 flex-1">
                          <span className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                            Seçili Görsel ({selectedProduct.id})
                          </span>
                          <p className="truncate text-sm font-semibold text-zinc-900 dark:text-white">
                            {selectedProduct.title}
                          </p>
                          <p className="text-xs text-zinc-500 dark:text-zinc-400">
                            {selectedProduct.articleType} · {selectedProduct.baseColour}
                          </p>
                        </div>
                      </div>
                    )}

                    <div className="mt-4 space-y-3">
                      <div>
                        <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
                          Ürün Görseli Seç
                        </label>
                        <select
                          value={selectedProductId}
                          onChange={(e) => setSelectedProductId(e.target.value)}
                          className="mt-1 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-medium text-zinc-800 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                        >
                          {catalog.map((p) => (
                            <option key={p.id} value={p.id}>
                              {p.id} — {p.title}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div>
                        <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
                          Satıcının Girdiği Başlık
                        </label>
                        <input
                          type="text"
                          value={sellerTitle}
                          onChange={(e) => setSellerTitle(e.target.value)}
                          className="mt-1 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-900 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                        />
                      </div>

                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
                            Satıcı Kategorisi
                          </label>
                          <input
                            type="text"
                            value={sellerCategory}
                            onChange={(e) => setSellerCategory(e.target.value)}
                            className="mt-1 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-900 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                          />
                        </div>
                        <div>
                          <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
                            Satıcı Rengi
                          </label>
                          <input
                            type="text"
                            value={sellerColour}
                            onChange={(e) => setSellerColour(e.target.value)}
                            className="mt-1 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-900 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                          />
                        </div>
                      </div>

                      <div className="flex flex-wrap gap-2 pt-1">
                        <button
                          type="button"
                          onClick={() => runMismatch()}
                          disabled={mismatchLoading}
                          className="flex-1 rounded-xl bg-zinc-900 px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-[#1d7347] dark:bg-white dark:text-zinc-900 dark:hover:bg-[#5ad494]"
                        >
                          {mismatchLoading ? "Analiz ediliyor..." : "Uyumluluğu Denetle"}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            if (!selectedProduct) return;
                            setSellerTitle(selectedProduct.title);
                            setSellerCategory(selectedProduct.articleType);
                            setSellerColour(selectedProduct.baseColour);
                            runMismatch({
                              productId: selectedProduct.id,
                              title: selectedProduct.title,
                              category: selectedProduct.articleType,
                              colour: selectedProduct.baseColour,
                            });
                          }}
                          className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2.5 text-xs font-semibold text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                        >
                          Uyumlu Örnek
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            const mismatch =
                              catalog.find(
                                (p) =>
                                  selectedProduct &&
                                  p.masterCategory !== selectedProduct.masterCategory &&
                                  p.baseColour.toLowerCase() !== selectedProduct.baseColour.toLowerCase()
                              ) ?? catalog[catalog.length - 1];
                            if (!mismatch) return;
                            setSellerTitle(mismatch.title);
                            setSellerCategory(mismatch.articleType);
                            setSellerColour(mismatch.baseColour);
                            runMismatch({
                              productId: selectedProduct?.id ?? selectedProductId,
                              title: mismatch.title,
                              category: mismatch.articleType,
                              colour: mismatch.baseColour,
                            });
                          }}
                          className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-100 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300"
                        >
                          Uyumsuz Örnek
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Right: Radial alignment gauge & signals */}
                  <div className="lg:col-span-7">
                    {mismatchResult ? (
                      <MismatchGauge result={mismatchResult} />
                    ) : (
                      <div className="flex h-full min-h-[300px] items-center justify-center rounded-3xl border border-dashed border-zinc-300 text-sm text-zinc-500 dark:border-zinc-700">
                        Denetim sonucu burada görüntülenecek.
                      </div>
                    )}
                  </div>
                </div>
              </motion.div>
            )}

            {activeTab === "benchmark" && (
              <motion.div
                key="benchmark"
                initial={{ opacity: 0.92, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.16, ease: "easeOut" }}
              >
                {metrics ? (
                  <BenchmarkBento data={metrics} />
                ) : (
                  <div className="rounded-3xl border border-dashed border-zinc-300 p-12 text-center text-sm text-zinc-500 dark:border-zinc-700">
                    Metrikler yükleniyor...
                  </div>
                )}
              </motion.div>
            )}
        </div>
      </main>
    </div>
  );
}
