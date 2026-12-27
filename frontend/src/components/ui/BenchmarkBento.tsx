import { useState } from "react";
import { CheckCircle2 } from "lucide-react";
import { cn, formatPct } from "../../lib/utils";
import type { MetricsPayload } from "../../types";

interface BenchmarkBentoProps {
  data: MetricsPayload;
}

const DOMAIN_LABELS: Record<string, string> = {
  Fashion: "Moda",
  Electronics: "Elektronik",
  "Home & Kitchen": "Ev & Yaşam",
  "Beauty & Care": "Kozmetik",
};

const DOMAIN_ORDER = ["Fashion", "Electronics", "Home & Kitchen", "Beauty & Care"];

export function BenchmarkBento({ data }: BenchmarkBentoProps) {
  const md = data.multidomain ?? null;
  const [view, setView] = useState<"multidomain" | "fashion44k">(
    md ? "multidomain" : "fashion44k"
  );

  const isMD = view === "multidomain" && md !== null;

  const t2iBase = isMD ? md.zero_shot.text_to_image : data.baseline?.text_to_image;
  const t2iFine = isMD ? md.finetuned.text_to_image : data.finetuned?.text_to_image;
  const visBase = isMD ? md.zero_shot.visual_search_articleType : data.baseline?.visual_search_articleType;
  const visFine = isMD ? md.finetuned.visual_search_articleType : data.finetuned?.visual_search_articleType;
  const misBase = isMD ? md.zero_shot.mismatch_detection.overall : data.baseline?.mismatch_detection?.overall;
  const misFine = isMD ? md.finetuned.mismatch_detection.overall : data.finetuned?.mismatch_detection?.overall;

  const rows = [
    {
      label: "Metin → Ürün (İlk Sonuç Doğruluğu · Recall@1)",
      base: t2iBase?.["recall@1"] ?? 0,
      fine: t2iFine?.["recall@1"] ?? 0,
    },
    {
      label: "Metin → Ürün (İlk 5'te Bulma · Recall@5)",
      base: t2iBase?.["recall@5"] ?? 0,
      fine: t2iFine?.["recall@5"] ?? 0,
    },
    {
      label: "Metin → Ürün (İlk 10'da Bulma · Recall@10)",
      base: t2iBase?.["recall@10"] ?? 0,
      fine: t2iFine?.["recall@10"] ?? 0,
    },
    {
      label: "Sıralama Kalitesi (MRR@10)",
      base: t2iBase?.["mrr@10"] ?? 0,
      fine: t2iFine?.["mrr@10"] ?? 0,
    },
    {
      label: "Görsel Benzerlik (Hit@1)",
      base: visBase?.["hit@1"] ?? 0,
      fine: visFine?.["hit@1"] ?? 0,
    },
    {
      label: "Hatalı İlan Yakalama (ROC-AUC)",
      base: misBase?.roc_auc ?? 0,
      fine: misFine?.roc_auc ?? 0,
    },
  ];

  const r1Delta =
    t2iFine?.["recall@1"] !== undefined && t2iBase?.["recall@1"] !== undefined
      ? ((t2iFine["recall@1"] - t2iBase["recall@1"]) * 100).toFixed(1)
      : null;

  const kpis = [
    {
      title: "İlk Sonuç Doğruluğu",
      value: formatPct(t2iFine?.["recall@1"] ?? t2iBase?.["recall@1"]),
      sub: r1Delta ? `Eğitimle +${r1Delta} puan artış` : "Zero-shot baseline",
      hero: true,
    },
    {
      title: isMD ? "Alanlar Arası İlan Kontrolü" : "Hatalı İlan Yakalama",
      value: (isMD
        ? md.finetuned.mismatch_detection.cross_domain_roc_auc ?? misFine?.roc_auc ?? 0
        : misFine?.roc_auc ?? misBase?.roc_auc ?? 0
      ).toFixed(4),
      sub: `Genel F1: ${(misFine?.best_f1 ?? misBase?.best_f1 ?? 0).toFixed(3)}`,
      hero: false,
    },
    {
      title: "Görsel Arama (Hit@1)",
      value: formatPct(visFine?.["hit@1"] ?? visBase?.["hit@1"]),
      sub: `İlk 5 Precision: ${formatPct(visFine?.["precision@5"] ?? visBase?.["precision@5"])}`,
      hero: false,
    },
    {
      title: "Eğitilen Veri Seti",
      value: (isMD
        ? md.catalog_size
        : data.baseline?.catalog_size ?? data.finetuned?.catalog_size ?? 44419
      ).toLocaleString("tr-TR"),
      sub: isMD
        ? `4 Alan · Test: ${md.test_size.toLocaleString("tr-TR")} ürün`
        : "Kaggle Tesla T4 x2 GPU",
      hero: false,
    },
  ];

  const epochs = isMD ? md.training_history : data.training_history ?? [];
  const trainMetaLabel = isMD
    ? `3 epoch · 2 × Tesla T4 · ${(md.elapsed_seconds / 60).toFixed(1)} dk`
    : "3 epoch · 2 × Tesla T4 · ~21 dk";

  return (
    <div className="space-y-6">
      {/* Calm status header + clean 2-pill switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-display text-xl font-bold text-zinc-900 dark:text-white">
            Eğitim Öncesi ve Sonrası Performans
          </h2>
          <p className="mt-0.5 text-sm text-zinc-500 dark:text-zinc-400">
            {isMD
              ? `Kaggle bulut GPU üzerinde 4 e-ticaret alanından ${md.test_size.toLocaleString("tr-TR")} test ürünüyle ölçülen gerçek SigLIP sonuçları.`
              : "Kaggle bulut GPU üzerinde 4.445 moda test ürünüyle ölçülen gerçek SigLIP sonuçları."}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {md && (
            <div className="inline-flex items-center rounded-full bg-zinc-100 p-1 dark:bg-zinc-900">
              <button
                type="button"
                onClick={() => setView("multidomain")}
                className={cn(
                  "rounded-full px-3.5 py-1 text-xs font-semibold transition",
                  view === "multidomain"
                    ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-white"
                    : "text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white"
                )}
              >
                Multi-Domain (4 Alan)
              </button>
              <button
                type="button"
                onClick={() => setView("fashion44k")}
                className={cn(
                  "rounded-full px-3.5 py-1 text-xs font-semibold transition",
                  view === "fashion44k"
                    ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-white"
                    : "text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white"
                )}
              >
                Moda 44K
              </button>
            </div>
          )}
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#eef7f2] px-3 py-1 text-xs font-semibold text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Doğrulandı
          </span>
        </div>
      </div>

      {/* Clean 4 KPI cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((kpi) => (
          <div
            key={kpi.title}
            className={
              kpi.hero
                ? "rounded-2xl bg-[#1d7347] p-5 text-white shadow-sm"
                : "rounded-2xl border border-zinc-200/80 bg-white p-5 dark:border-zinc-800 dark:bg-[#141618]"
            }
          >
            <p
              className={
                kpi.hero
                  ? "text-xs font-medium text-white/80"
                  : "text-xs font-medium text-zinc-500 dark:text-zinc-400"
              }
            >
              {kpi.title}
            </p>
            <p className="mt-2 font-display text-3xl font-bold tabular-nums tracking-tight">
              {kpi.value}
            </p>
            <p
              className={
                kpi.hero
                  ? "mt-1 text-xs text-white/85"
                  : "mt-1 text-xs text-zinc-500 dark:text-zinc-400"
              }
            >
              {kpi.sub}
            </p>
          </div>
        ))}
      </div>

      {/* Clean 4-Domain Breakdown grid (Multi-Domain view only) */}
      {isMD && (
        <div className="rounded-3xl border border-zinc-200/80 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618]">
          <div className="pb-4">
            <h3 className="font-display text-base font-bold text-zinc-900 dark:text-white">
              Alan Bazlı Doğruluk (Text → Image)
            </h3>
            <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
              Her e-ticaret alanında eğitim öncesi ve fine-tuned SigLIP sonuçları.
            </p>
          </div>
          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            {DOMAIN_ORDER.filter((d) => md.finetuned.per_domain[d]).map((dom) => {
              const zb = md.zero_shot.per_domain[dom];
              const ft = md.finetuned.per_domain[dom];
              const dPts = ((ft["recall@1"] - zb["recall@1"]) * 100).toFixed(1);
              return (
                <div
                  key={dom}
                  className="rounded-2xl bg-[#f7f8f8] p-4 dark:bg-zinc-900"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-zinc-900 dark:text-white">
                      {DOMAIN_LABELS[dom] ?? dom}
                    </span>
                    <span className="rounded-full bg-[#eef7f2] px-2 py-0.5 text-[11px] font-semibold tabular-nums text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]">
                      +{dPts}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-zinc-500 dark:text-zinc-400">
                    {md.domain_counts[dom]?.toLocaleString("tr-TR")} ürün · Test: {ft.count}
                  </p>
                  <div className="mt-3 space-y-2">
                    <div>
                      <div className="flex justify-between text-[11px] tabular-nums">
                        <span className="text-zinc-500 dark:text-zinc-400">Recall@1</span>
                        <span className="font-semibold text-zinc-900 dark:text-white">
                          {formatPct(zb["recall@1"], 1)} → {formatPct(ft["recall@1"], 1)}
                        </span>
                      </div>
                      <div className="relative mt-1 h-2 overflow-hidden rounded-full bg-zinc-200/80 dark:bg-zinc-800">
                        <div
                          className="absolute inset-y-0 left-0 rounded-full bg-[#1d7347] transition-all duration-500"
                          style={{ width: `${Math.min(ft["recall@1"] * 100, 100)}%` }}
                        />
                        <div
                          className="absolute inset-y-0 left-0 rounded-full bg-zinc-900/20 dark:bg-white/25"
                          style={{ width: `${Math.min(zb["recall@1"] * 100, 100)}%` }}
                        />
                      </div>
                    </div>
                    <div className="flex justify-between text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                      <span>Recall@5</span>
                      <span className="font-medium text-zinc-700 dark:text-zinc-200">
                        {formatPct(ft["recall@5"], 1)}
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Readable Horizontal Before / After Comparison */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-3xl border border-zinc-200/80 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-4">
            <h3 className="font-display text-base font-bold text-zinc-900 dark:text-white">
              Genel Karşılaştırma
            </h3>
            <div className="flex items-center gap-4 text-xs text-zinc-500 dark:text-zinc-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-zinc-300 dark:bg-zinc-600" />
                Eğitim Öncesi
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#1d7347]" />
                Fine-Tuned
              </span>
            </div>
          </div>

          <div className="space-y-4">
            {rows.map((r) => {
              const deltaPts = (r.fine - r.base) * 100;
              return (
                <div key={r.label} className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-zinc-800 dark:text-zinc-200">{r.label}</span>
                    <div className="flex items-center gap-2 tabular-nums">
                      <span className="text-zinc-500 dark:text-zinc-400">
                        {formatPct(r.base, 1)}
                      </span>
                      <span className="text-zinc-300 dark:text-zinc-600">→</span>
                      <span className="font-bold text-zinc-900 dark:text-white">
                        {formatPct(r.fine, 1)}
                      </span>
                      <span
                        className={cn(
                          "rounded-full px-2 py-0.5 text-[11px] font-semibold",
                          deltaPts >= 0
                            ? "bg-[#eef7f2] text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]"
                            : "bg-zinc-100 text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300"
                        )}
                      >
                        {deltaPts >= 0 ? `+${deltaPts.toFixed(1)}` : deltaPts.toFixed(1)}
                      </span>
                    </div>
                  </div>
                  <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                    <div
                      className="absolute inset-y-0 left-0 rounded-full bg-[#1d7347] transition-all duration-500"
                      style={{ width: `${Math.min(Math.max(r.fine, r.base) * 100, 100)}%` }}
                    />
                    <div
                      className="absolute inset-y-0 left-0 rounded-full bg-zinc-900/20 dark:bg-white/25"
                      style={{ width: `${Math.min(r.base * 100, 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Clean 3-row training summary */}
        <div className="rounded-3xl border border-zinc-200/80 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-4">
          <h3 className="font-display text-base font-bold text-zinc-900 dark:text-white">
            Eğitim Adımları
          </h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
            {trainMetaLabel}
          </p>

          <div className="mt-4 space-y-2.5">
            {epochs.map((ep) => (
              <div
                key={ep.epoch}
                className="flex items-center justify-between rounded-2xl bg-[#f7f8f8] px-4 py-3 dark:bg-zinc-900"
              >
                <div>
                  <p className="text-xs font-semibold text-zinc-900 dark:text-white">
                    Epoch {ep.epoch}
                  </p>
                  <p className="text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400">
                    Loss {ep.train_loss.toFixed(2)}
                  </p>
                </div>
                <span className="rounded-full bg-[#eef7f2] px-2.5 py-0.5 text-xs font-semibold tabular-nums text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]">
                  R@1 {formatPct(ep.val_text_to_image["recall@1"], 1)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
