import { ShieldCheck, Sparkles } from "lucide-react";
import { formatPct } from "../lib/utils";
import type { ProductItem } from "../types";

interface ProductCardProps {
  item: ProductItem;
  onFindSimilar: (item: ProductItem) => void;
  onAuditMismatch: (item: ProductItem) => void;
}

const DOMAIN_LABELS: Record<string, string> = {
  Electronics: "Elektronik",
  Fashion: "Moda",
  "Home & Kitchen": "Ev & Yaşam",
  "Beauty & Care": "Kozmetik",
};

export function ProductCard({ item, onFindSimilar, onAuditMismatch }: ProductCardProps) {
  const domainLabel = DOMAIN_LABELS[item.domain ?? "Fashion"] ?? item.domain ?? "Moda";
  const subtitle =
    item.gender && item.gender !== "Unisex"
      ? `${item.articleType} · ${item.baseColour} · ${item.gender}`
      : `${item.articleType} · ${item.baseColour}`;

  return (
    <div className="group flex flex-col overflow-hidden rounded-2xl border border-zinc-200/80 bg-white transition-all duration-200 hover:-translate-y-0.5 hover:border-zinc-300 hover:shadow-md hover:shadow-zinc-900/5 dark:border-zinc-800/90 dark:bg-[#141618] dark:hover:border-zinc-700">
      <div className="relative aspect-[4/5] overflow-hidden bg-white p-3">
        {item.image_url ? (
          <img
            src={item.image_url}
            alt={item.title}
            loading="lazy"
            className="h-full w-full object-contain transition-transform duration-300 group-hover:scale-[1.03]"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-xs text-zinc-400">
            {item.id}
          </div>
        )}

        <span className="absolute left-2.5 top-2.5 rounded-full border border-zinc-200/80 bg-white/90 px-2 py-0.5 text-[10px] font-semibold text-zinc-600 backdrop-blur-sm">
          {domainLabel}
        </span>

        {item.score !== undefined && (
          <span className="absolute right-2.5 top-2.5 rounded-full bg-zinc-900/85 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-white backdrop-blur-sm">
            {formatPct(Math.max(0, Math.min(1, item.score)), 0)}
          </span>
        )}
      </div>

      <div className="flex flex-1 flex-col p-3.5">
        <h3 className="line-clamp-1 text-sm font-semibold text-zinc-900 dark:text-zinc-100">
          {item.title}
        </h3>
        <p className="mt-0.5 truncate text-xs text-zinc-500 dark:text-zinc-400">
          {subtitle}
        </p>

        <div className="mt-3 flex items-center gap-2">
          <button
            type="button"
            onClick={() => onFindSimilar(item)}
            className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-zinc-100 px-3 py-2 text-xs font-semibold text-zinc-800 transition hover:bg-[#1d7347] hover:text-white dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-[#1d7347]"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>Benzerlerini Bul</span>
          </button>
          <button
            type="button"
            onClick={() => onAuditMismatch(item)}
            title="Bu ilanı kontrol et"
            aria-label="Bu ilanı kontrol et"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-zinc-200 text-zinc-500 transition hover:border-zinc-300 hover:bg-zinc-50 hover:text-zinc-900 dark:border-zinc-700 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-white"
          >
            <ShieldCheck className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
