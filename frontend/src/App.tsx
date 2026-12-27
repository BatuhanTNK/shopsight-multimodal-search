import { useEffect, useState } from "react";
import { BarChart3, Moon, Search, ShieldCheck, SlidersHorizontal, Sparkles, Sun } from "lucide-react";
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

const DOMAIN_LABELS: Record<string, string> = {
  Electronics: "Elektronik",
  "Home & Kitchen": "Ev & Yaşam",
  "Beauty & Care": "Kozmetik",
  Fashion: "Moda",
};

const CATEGORY_CHIPS: { label: string; query?: string; domain?: string }[] = [
  { label: "Tümü", query: "", domain: "" },
  { label: "Elektronik", domain: "Electronics" },
  { label: "Ev & Yaşam", domain: "Home & Kitchen" },
  { label: "Kozmetik", domain: "Beauty & Care" },
  { label: "Moda", domain: "Fashion" },
  { label: "Cüzdan", query: "cüzdan" },
  { label: "Kulaklık", query: "kulaklık" },
  { label: "Ayakkabı", query: "ayakkabı" },
  { label: "Saat", query: "saat" },
  { label: "Çanta", query: "çanta" },
];

export default function App() {
  const [darkMode, setDarkMode] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>("search");

  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [catalog, setCatalog] = useState<ProductItem[]>([]);
  const [filtersMeta, setFiltersMeta] = useState<{
    domains: string[];
    genders: string[];
    categories: string[];
    colours: string[];
  }>({ domains: [], genders: [], categories: [], colours: [] });

  // Search state
  const [queryText, setQueryText] = useState("");
  const [activeChip, setActiveChip] = useState("Tümü");
  const [activeDomain, setActiveDomain] = useState("");
  const [searchMode, setSearchMode] = useState<SearchMode>("hybrid");
  const [alpha, setAlpha] = useState(0.6);
  const [attachment, setAttachment] = useState<AttachedMedia | null>(null);
  const [showFilters, setShowFilters] = useState(false);
  const [filterGender, setFilterGender] = useState("");
  const [filterColour, setFilterColour] = useState("");
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const [modelStatus, setModelStatus] = useState<{ pct: number; text: string } | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);

  // Mismatch state
  const [selectedProductId, setSelectedProductId] = useState<string>("");
  const [sellerTitle, setSellerTitle] = useState("");
  const [sellerCategory, setSellerCategory] = useState("");
  const [sellerColour, setSellerColour] = useState("");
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
        if (catData.items.length > 0) {
          setSelectedProductId(catData.items[0].id);
          setSellerTitle(catData.items[0].title);
        }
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
          const items: ProductItem[] = catData.items ?? [];
          setCatalog(items);
          if (items.length > 0) {
            setSelectedProductId(items[0].id);
            setSellerTitle(items[0].title);
          }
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
    domainOverride?: string;
    genderOverride?: string;
    colourOverride?: string;
  }) {
    setSearchLoading(true);
    setSearchError(null);
    const q = overrides?.queryTextOverride ?? queryText;
    const att = overrides?.attachmentOverride !== undefined ? overrides.attachmentOverride : attachment;
    const dom = overrides?.domainOverride ?? activeDomain;
    const g = overrides?.genderOverride ?? filterGender;
    const col = overrides?.colourOverride ?? filterColour;

    let effectiveMode: SearchMode = overrides?.modeOverride ?? searchMode;
    if (att && q.trim()) effectiveMode = "hybrid";
    else if (att) effectiveMode = "visual";
    else if (q.trim()) effectiveMode = "text";
    else effectiveMode = "hybrid";

    // Compute real 768-dim SigLIP embedding strictly on CPU (WASM, 0% GPU) for uploaded photos
    let imageEmbedding: number[] | null = att?.imageEmbedding ?? null;
    if (att?.imageBase64 && !imageEmbedding) {
      try {
        const { encodeUploadedImageWithSigLIP } = await import("./lib/browserSiglip");
        imageEmbedding = await encodeUploadedImageWithSigLIP(att.imageBase64, (pct, status) => {
          setModelStatus({ pct, text: status });
        });
        const cachedAtt: AttachedMedia = { ...att, imageEmbedding };
        setAttachment(cachedAtt);
      } catch (err) {
        setModelStatus(null);
        setSearchLoading(false);
        setSearchError(
          err instanceof Error
            ? `Görsel AI modeli yüklenemedi: ${err.message}`
            : "Görsel AI modeli yüklenemedi."
        );
        return;
      } finally {
        setModelStatus(null);
      }
    }

    if (IS_STATIC_DEMO) {
      try {
        const data = await runStaticSearch({
          query_text: q,
          sample_product_id: att?.sampleProductId ?? null,
          image_base64: imageEmbedding ? null : att?.imageBase64 ?? null,
          image_embedding: imageEmbedding,
          mode: effectiveMode,
          alpha,
          top_k: 12,
          domain: dom || null,
          gender: g || null,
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
          image_base64: imageEmbedding ? null : att?.imageBase64 ?? null,
          image_embedding: imageEmbedding,
          mode: effectiveMode,
          alpha,
          top_k: 12,
          domain: dom || null,
          gender: g || null,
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
    const pid = overrides?.productId ?? selectedProductId;
    if (!pid) return;
    setMismatchLoading(true);
    if (IS_STATIC_DEMO) {
      setMismatchResult(
        runStaticMismatch({
          sample_product_id: pid,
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
          sample_product_id: pid,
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

  const handleClearAll = () => {
    setQueryText("");
    setActiveChip("Tümü");
    setActiveDomain("");
    setAttachment(null);
    setFilterGender("");
    setFilterColour("");
    setSearchMode("hybrid");
    runSearch({
      queryTextOverride: "",
      modeOverride: "hybrid",
      attachmentOverride: null,
      domainOverride: "",
      genderOverride: "",
      colourOverride: "",
    });
  };

  const handleFindSimilar = (item: ProductItem) => {
    const newAtt: AttachedMedia = {
      label: item.title,
      previewUrl: item.image_url,
      sampleProductId: item.id,
    };
    setAttachment(newAtt);
    setQueryText("");
    setActiveChip("Tümü");
    setActiveDomain("");
    setSearchMode("visual");
    setActiveTab("search");
    runSearch({
      queryTextOverride: "",
      modeOverride: "visual",
      attachmentOverride: newAtt,
      domainOverride: "",
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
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
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const selectedProduct = catalog.find((p) => p.id === selectedProductId) ?? catalog[0];
  const quickPickProducts = catalog.slice(0, 6);

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: "search", label: "Keşfet & Ara", icon: <Search className="h-4 w-4" /> },
    { id: "mismatch", label: "İlan Kontrolü", icon: <ShieldCheck className="h-4 w-4" /> },
    { id: "benchmark", label: "Model Performansı", icon: <BarChart3 className="h-4 w-4" /> },
  ];

  const activeFilterCount = (activeDomain ? 1 : 0) + (filterGender ? 1 : 0) + (filterColour ? 1 : 0);

  return (
    <div className="min-h-screen bg-[#f7f8f8] text-zinc-900 transition-colors dark:bg-[#0c0d0e] dark:text-zinc-100">
      {/* Single Calm Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-zinc-200/70 bg-white/90 backdrop-blur-md dark:border-zinc-800/80 dark:bg-[#0c0d0e]/90">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          {/* Brand */}
          <button
            type="button"
            onClick={() => setActiveTab("search")}
            className="flex shrink-0 items-center gap-2.5"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#1d7347] text-white">
              <Sparkles className="h-4 w-4" />
            </div>
            <span className="font-display text-base font-bold tracking-tight">ShopSight</span>
          </button>

          {/* Clean 3-tab navigation */}
          <nav className="hidden items-center gap-1 rounded-full bg-zinc-100 p-1 dark:bg-zinc-900 md:flex">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  setActiveTab(tab.id);
                  if (tab.id === "mismatch" && !mismatchResult && selectedProduct) {
                    runMismatch({
                      productId: selectedProduct.id,
                      title: sellerTitle || selectedProduct.title,
                    });
                  }
                }}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-semibold transition",
                  activeTab === tab.id
                    ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-white"
                    : "text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                )}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            ))}
          </nav>

          {/* Right actions */}
          <div className="flex shrink-0 items-center gap-2">
            {health?.catalog_size ? (
              <span className="hidden rounded-full bg-zinc-100 px-3 py-1 text-xs font-medium text-zinc-600 dark:bg-zinc-900 dark:text-zinc-300 lg:inline-flex">
                {health.catalog_size} HD Ürün
              </span>
            ) : null}
            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label="Tema değiştir"
              className="flex h-9 w-9 items-center justify-center rounded-full border border-zinc-200 text-zinc-600 transition hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Mobile tab strip */}
        <div className="flex items-center justify-center gap-1 border-t border-zinc-100 px-3 py-2 dark:border-zinc-800/80 md:hidden">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => {
                setActiveTab(tab.id);
                if (tab.id === "mismatch" && !mismatchResult && selectedProduct) {
                  runMismatch({
                    productId: selectedProduct.id,
                    title: sellerTitle || selectedProduct.title,
                  });
                }
              }}
              className={cn(
                "flex-1 rounded-full px-2 py-1.5 text-center text-xs font-semibold transition",
                activeTab === tab.id
                  ? "bg-zinc-900 text-white dark:bg-white dark:text-zinc-900"
                  : "text-zinc-500 dark:text-zinc-400"
              )}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 pb-16 pt-6 sm:px-6">
        {activeTab === "search" && (
          <div className="space-y-5">
            {/* Streamlined search bar */}
            <div className="mx-auto max-w-3xl">
              <LiquidMultimodalInput
                queryText={queryText}
                onQueryTextChange={(val) => {
                  setQueryText(val);
                  if (!val.trim()) setActiveChip("Tümü");
                }}
                mode={searchMode}
                onModeChange={setSearchMode}
                alpha={alpha}
                onAlphaChange={setAlpha}
                attachment={attachment}
                onAttachmentChange={setAttachment}
                onSubmit={() => {
                  setActiveChip(queryText.trim() ? "" : "Tümü");
                  runSearch();
                }}
                onClear={handleClearAll}
                loading={searchLoading}
              />
            </div>

            {/* Clean horizontal category chips + optional filter toggle */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {CATEGORY_CHIPS.map((chip) => {
                  const isActive = activeChip === chip.label;
                  return (
                    <button
                      key={chip.label}
                      type="button"
                      onClick={() => {
                        setActiveChip(chip.label);
                        setAttachment(null);
                        if (chip.domain !== undefined) {
                          setActiveDomain(chip.domain);
                          setQueryText("");
                          runSearch({
                            queryTextOverride: "",
                            modeOverride: "hybrid",
                            attachmentOverride: null,
                            domainOverride: chip.domain,
                          });
                        } else {
                          const q = chip.query ?? "";
                          setActiveDomain("");
                          setQueryText(q);
                          runSearch({
                            queryTextOverride: q,
                            modeOverride: q ? "text" : "hybrid",
                            attachmentOverride: null,
                            domainOverride: "",
                          });
                        }
                      }}
                      className={cn(
                        "rounded-full px-3.5 py-1.5 text-xs font-semibold transition",
                        isActive
                          ? "bg-zinc-900 text-white dark:bg-white dark:text-zinc-900"
                          : "border border-zinc-200/80 bg-white text-zinc-600 hover:border-zinc-300 hover:text-zinc-900 dark:border-zinc-800 dark:bg-[#141618] dark:text-zinc-300 dark:hover:text-white"
                      )}
                    >
                      {chip.label}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => setShowFilters((s) => !s)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-semibold transition",
                  showFilters || activeFilterCount > 0
                    ? "border-[#1d7347] bg-[#eef7f2] text-[#175c39] dark:border-[#2a9d63] dark:bg-[#13261c] dark:text-[#6fe0a4]"
                    : "border-zinc-200/80 bg-white text-zinc-600 hover:border-zinc-300 dark:border-zinc-800 dark:bg-[#141618] dark:text-zinc-300"
                )}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                <span>Filtre{activeFilterCount > 0 ? ` (${activeFilterCount})` : ""}</span>
              </button>
            </div>

            {/* Collapsible secondary filters (hidden by default for calm UI) */}
            {showFilters && (
              <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-zinc-200/80 bg-white p-3.5 dark:border-zinc-800 dark:bg-[#141618]">
                <select
                  aria-label="Kategori alanı filtresi"
                  value={activeDomain}
                  onChange={(e) => {
                    const dom = e.target.value;
                    setActiveDomain(dom);
                    setActiveChip(dom ? DOMAIN_LABELS[dom] ?? "" : "Tümü");
                    runSearch({ domainOverride: dom });
                  }}
                  className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-700 outline-none focus:border-[#1d7347] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                >
                  <option value="">Tüm Alanlar</option>
                  {filtersMeta.domains.map((d) => (
                    <option key={d} value={d}>
                      {DOMAIN_LABELS[d] ?? d}
                    </option>
                  ))}
                </select>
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
                {activeFilterCount > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setActiveDomain("");
                      setActiveChip("Tümü");
                      setFilterGender("");
                      setFilterColour("");
                      runSearch({ domainOverride: "", genderOverride: "", colourOverride: "" });
                    }}
                    className="text-xs font-semibold text-[#1d7347] hover:underline dark:text-[#6fe0a4]"
                  >
                    Filtreleri temizle
                  </button>
                )}
              </div>
            )}

            {modelStatus && (
              <div className="mx-auto max-w-3xl rounded-2xl border border-[#1d7347]/20 bg-[#eef7f2] px-4 py-3 dark:border-[#2a9d63]/30 dark:bg-[#13261c]">
                <div className="flex items-center justify-between gap-2 text-xs font-medium text-[#175c39] dark:text-[#6fe0a4]">
                  <span>{modelStatus.text}</span>
                  <span className="tabular-nums">%{modelStatus.pct}</span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-[#1d7347]/15">
                  <div
                    className="h-full rounded-full bg-[#1d7347] transition-all duration-300"
                    style={{ width: `${Math.max(4, modelStatus.pct)}%` }}
                  />
                </div>
              </div>
            )}

            {searchResult?.detected_label && !modelStatus && (
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold",
                    searchResult.detected_in_catalog === false
                      ? "bg-amber-50 text-amber-800 border border-amber-200 dark:bg-amber-950/40 dark:text-amber-200 dark:border-amber-900"
                      : "bg-[#eef7f2] text-[#175c39] border border-[#1d7347]/20 dark:bg-[#13261c] dark:text-[#6fe0a4] dark:border-[#2a9d63]/30"
                  )}
                >
                  <span>Algılanan: {searchResult.detected_label}</span>
                  <span className="opacity-60">· SigLIP-768 (CPU)</span>
                </span>
              </div>
            )}

            {searchError && (
              <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
                {searchError}
              </div>
            )}

            {/* Clean 4-column HD Product Grid immediately above the fold */}
            <div className="grid gap-4 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
              {(searchResult?.results ?? []).map((item) => (
                <ProductCard
                  key={item.id}
                  item={item}
                  onFindSimilar={handleFindSimilar}
                  onAuditMismatch={handleSendToAudit}
                />
              ))}
            </div>

            {searchResult && searchResult.results.length === 0 && (
              <div className="rounded-2xl border border-dashed border-zinc-300 bg-white py-12 px-4 text-center dark:border-zinc-800 dark:bg-[#141618]">
                <p className="text-sm font-medium text-zinc-700 dark:text-zinc-300">
                  {searchResult.empty_reason || "Bu filtrelerle ürün bulunamadı."}
                </p>
                <button
                  type="button"
                  onClick={handleClearAll}
                  className="mt-3 rounded-full bg-zinc-900 px-4 py-1.5 text-xs font-semibold text-white dark:bg-white dark:text-zinc-900"
                >
                  Tüm ürünleri göster
                </button>
              </div>
            )}
          </div>
        )}

        {activeTab === "mismatch" && (
          <div className="mx-auto max-w-5xl space-y-5">
            <div>
              <h2 className="font-display text-xl font-bold text-zinc-900 dark:text-white">
                İlan Doğruluk Kontrolü
              </h2>
              <p className="mt-0.5 text-sm text-zinc-500 dark:text-zinc-400">
                Bir ürün görseli seç ve satıcının yazdığı başlıkla uyuşup uyuşmadığını anında gör.
              </p>
            </div>

            <div className="grid gap-5 lg:grid-cols-12">
              <div className="space-y-5 rounded-3xl border border-zinc-200/80 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-5">
                {/* Visual thumbnail quick picker */}
                <div>
                  <label className="text-xs font-semibold text-zinc-600 dark:text-zinc-400">
                    1. Görsel seç
                  </label>
                  <div className="mt-2 grid grid-cols-6 gap-2">
                    {quickPickProducts.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          setSelectedProductId(p.id);
                          setSellerTitle(p.title);
                          setSellerCategory("");
                          setSellerColour("");
                          runMismatch({ productId: p.id, title: p.title, category: "", colour: "" });
                        }}
                        title={p.title}
                        className={cn(
                          "aspect-square overflow-hidden rounded-xl border-2 bg-white p-1 transition",
                          selectedProductId === p.id
                            ? "border-[#1d7347] ring-2 ring-[#1d7347]/20"
                            : "border-zinc-200 hover:border-zinc-400"
                        )}
                      >
                        <img
                          src={p.image_url}
                          alt={p.title}
                          className="h-full w-full object-contain"
                        />
                      </button>
                    ))}
                  </div>
                </div>

                {selectedProduct && (
                  <div className="flex items-center gap-3 rounded-2xl bg-[#f7f8f8] p-3 dark:bg-zinc-900">
                    <img
                      src={selectedProduct.image_url}
                      alt={selectedProduct.title}
                      className="h-16 w-16 rounded-xl bg-white object-contain p-1"
                    />
                    <div className="min-w-0">
                      <p className="truncate text-sm font-semibold text-zinc-900 dark:text-white">
                        {selectedProduct.title}
                      </p>
                      <p className="text-xs text-zinc-500 dark:text-zinc-400">
                        {selectedProduct.articleType} · {selectedProduct.baseColour}
                      </p>
                    </div>
                  </div>
                )}

                {/* Single clean title input */}
                <div>
                  <label className="text-xs font-semibold text-zinc-600 dark:text-zinc-400">
                    2. Satıcı başlığını yaz
                  </label>
                  <input
                    type="text"
                    value={sellerTitle}
                    onChange={(e) => setSellerTitle(e.target.value)}
                    placeholder="Örn: Nike Black Running Shoes"
                    className="mt-1.5 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2.5 text-sm text-zinc-900 outline-none focus:border-[#1d7347] focus:ring-2 focus:ring-[#1d7347]/15 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                  />
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => runMismatch({ category: "", colour: "" })}
                    disabled={mismatchLoading}
                    className="flex-1 rounded-xl bg-[#1d7347] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#175c39]"
                  >
                    {mismatchLoading ? "Kontrol ediliyor..." : "Kontrol Et"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (!selectedProduct) return;
                      setSellerTitle(selectedProduct.title);
                      setSellerCategory("");
                      setSellerColour("");
                      runMismatch({
                        productId: selectedProduct.id,
                        title: selectedProduct.title,
                        category: "",
                        colour: "",
                      });
                    }}
                    className="rounded-xl border border-zinc-200 px-3 py-2.5 text-xs font-semibold text-zinc-700 transition hover:bg-zinc-50 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
                  >
                    Doğru İlan
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const mismatch =
                        catalog.find(
                          (p) =>
                            selectedProduct &&
                            (p.domain || "Fashion") !== (selectedProduct.domain || "Fashion") &&
                            p.baseColour.toLowerCase() !== selectedProduct.baseColour.toLowerCase()
                        ) ??
                        catalog.find(
                          (p) =>
                            selectedProduct &&
                            (p.domain || "Fashion") !== (selectedProduct.domain || "Fashion")
                        ) ??
                        catalog[catalog.length - 1];
                      if (!mismatch) return;
                      setSellerTitle(mismatch.title);
                      setSellerCategory("");
                      setSellerColour("");
                      runMismatch({
                        productId: selectedProduct?.id ?? selectedProductId,
                        title: mismatch.title,
                        category: "",
                        colour: "",
                      });
                    }}
                    className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-100 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300"
                  >
                    Hatalı İlan
                  </button>
                </div>
              </div>

              <div className="lg:col-span-7">
                {mismatchResult ? (
                  <MismatchGauge result={mismatchResult} />
                ) : (
                  <div className="flex h-full min-h-[280px] items-center justify-center rounded-3xl border border-dashed border-zinc-300 bg-white text-sm text-zinc-500 dark:border-zinc-800 dark:bg-[#141618]">
                    Sonuç burada görünecek.
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {activeTab === "benchmark" && (
          <div className="mx-auto max-w-5xl">
            {metrics ? (
              <BenchmarkBento data={metrics} />
            ) : (
              <div className="rounded-3xl border border-dashed border-zinc-300 p-12 text-center text-sm text-zinc-500 dark:border-zinc-700">
                Yükleniyor...
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
