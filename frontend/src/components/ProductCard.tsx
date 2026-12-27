import { motion } from "framer-motion";
import { ScanSearch, ShieldAlert } from "lucide-react";
import { formatPct } from "../lib/utils";
import type { ProductItem } from "../types";

interface ProductCardProps {
  item: ProductItem;
  onFindSimilar: (item: ProductItem) => void;
  onAuditMismatch: (item: ProductItem) => void;
}

export function ProductCard({ item, onFindSimilar, onAuditMismatch }: ProductCardProps) {
  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className="group flex flex-col overflow-hidden rounded-3xl border border-zinc-200/90 bg-white transition-all duration-200 hover:-translate-y-0.5 hover:border-zinc-300 hover:shadow-lg hover:shadow-zinc-900/5 dark:border-zinc-800 dark:bg-[#141618] dark:hover:border-zinc-700"
    >
      <div className="relative aspect-[4/5] overflow-hidden bg-white p-3 dark:bg-white/95">
        {item.image_url ? (
          <img
            src={item.image_url}
            alt={item.title}
            loading="lazy"
            className="h-full w-full object-contain transition-transform duration-300 group-hover:scale-[1.04]"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-xs font-medium text-zinc-400">
            {item.id}
          </div>
        )}

        {item.score !== undefined && (
          <div className="absolute right-3 top-3 rounded-full border border-white/70 bg-white/90 px-2.5 py-1 text-[11px] font-bold tabular-nums text-zinc-900 shadow-sm backdrop-blur dark:border-zinc-700 dark:bg-zinc-950/85 dark:text-white">
            {formatPct(Math.max(0, Math.min(1, item.score)), 1)}
          </div>
        )}
      </div>

      <div className="flex flex-1 flex-col p-4">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="rounded-full bg-zinc-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">
            {item.articleType}
          </span>
          <span className="rounded-full bg-zinc-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">
            {item.baseColour}
          </span>
        </div>

        <h3 className="mt-2 line-clamp-2 font-display text-sm font-semibold leading-snug text-zinc-900 dark:text-zinc-100">
          {item.title}
        </h3>
        <p className="mt-1 text-[11px] text-zinc-500 dark:text-zinc-400">
          {item.gender} · {item.usage} · {item.season}
        </p>

        <div className="mt-auto flex items-center gap-2 pt-3.5">
          <button
            type="button"
            onClick={() => onFindSimilar(item)}
            className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-zinc-900 px-2.5 py-2 text-[11px] font-semibold text-white transition hover:bg-[#1d7347] dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-[#5ad494]"
          >
            <ScanSearch className="h-3.5 w-3.5" />
            <span>Benzerleri</span>
          </button>
          <button
            type="button"
            onClick={() => onAuditMismatch(item)}
            className="inline-flex items-center justify-center gap-1 rounded-xl border border-zinc-200 bg-zinc-50 px-2.5 py-2 text-[11px] font-semibold text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800"
            title="Bu ürünü uyumsuzluk denetimine gönder"
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            <span>Denetle</span>
          </button>
        </div>
      </div>
    </motion.div>
  );
}
