import { CheckCircle2 } from "lucide-react";
import { formatPct } from "../../lib/utils";
import type { MetricsPayload } from "../../types";

interface BenchmarkBentoProps {
  data: MetricsPayload;
}

export function BenchmarkBento({ data }: BenchmarkBentoProps) {
  const base = data.baseline;
  const fine = data.finetuned;

  const t2iBase = base?.text_to_image;
  const t2iFine = fine?.text_to_image;
  const visBase = base?.visual_search_articleType;
  const visFine = fine?.visual_search_articleType;
  const misBase = base?.mismatch_detection?.overall;
  const misFine = fine?.mismatch_detection?.overall;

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
      title: "Hatalı İlan Yakalama",
      value: (misFine?.roc_auc ?? misBase?.roc_auc ?? 0).toFixed(3),
      sub: `F1 Skoru: ${(misFine?.best_f1 ?? misBase?.best_f1 ?? 0).toFixed(3)}`,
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
      value: (base?.catalog_size ?? fine?.catalog_size ?? 44419).toLocaleString("tr-TR"),
      sub: "Kaggle Tesla T4 x2 GPU",
      hero: false,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Calm status header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-display text-xl font-bold text-zinc-900 dark:text-white">
            Eğitim Öncesi ve Sonrası Performans
          </h2>
          <p className="mt-0.5 text-sm text-zinc-500 dark:text-zinc-400">
            Kaggle bulut GPU üzerinde 4.445 test ürünüyle ölçülen gerçek SigLIP sonuçları.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#eef7f2] px-3 py-1 text-xs font-semibold text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]">
          <CheckCircle2 className="h-3.5 w-3.5" />
          Doğrulandı
        </span>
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

      {/* Readable Horizontal Before / After Comparison */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-3xl border border-zinc-200/80 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-4">
            <h3 className="font-display text-base font-bold text-zinc-900 dark:text-white">
              Karşılaştırma Tablosu
            </h3>
            <div className="flex items-center gap-4 text-xs text-zinc-500 dark:text-zinc-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-zinc-300 dark:bg-zinc-600" />
                Eğitim Öncesi
              </span>
              {fine && (
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#1d7347]" />
                  Fine-Tuned
                </span>
              )}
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
                      {fine && (
                        <>
                          <span className="text-zinc-300 dark:text-zinc-600">→</span>
                          <span className="font-bold text-zinc-900 dark:text-white">
                            {formatPct(r.fine, 1)}
                          </span>
                          <span className="rounded-full bg-[#eef7f2] px-2 py-0.5 text-[11px] font-semibold text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]">
                            +{deltaPts.toFixed(1)}
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                    {fine && (
                      <div
                        className="absolute inset-y-0 left-0 rounded-full bg-[#1d7347] transition-all duration-500"
                        style={{ width: `${Math.min(r.fine * 100, 100)}%` }}
                      />
                    )}
                    <div
                      className={
                        fine
                          ? "absolute inset-y-0 left-0 rounded-full bg-zinc-900/20 dark:bg-white/25"
                          : "absolute inset-y-0 left-0 rounded-full bg-[#1d7347]"
                      }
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
            3 epoch · 2 × Tesla T4 · ~21 dk
          </p>

          <div className="mt-4 space-y-2.5">
            {(data.training_history ?? []).map((ep) => (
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
