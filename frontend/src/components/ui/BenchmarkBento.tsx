import { motion } from "framer-motion";
import { ArrowUpRight, CheckCircle2, Clock3, Cpu, Layers } from "lucide-react";
import { cn, formatPct } from "../../lib/utils";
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

  const comparisons = [
    {
      label: "T→I Recall@1",
      base: t2iBase?.["recall@1"] ?? 0,
      fine: t2iFine?.["recall@1"] ?? 0,
    },
    {
      label: "T→I Recall@5",
      base: t2iBase?.["recall@5"] ?? 0,
      fine: t2iFine?.["recall@5"] ?? 0,
    },
    {
      label: "T→I Recall@10",
      base: t2iBase?.["recall@10"] ?? 0,
      fine: t2iFine?.["recall@10"] ?? 0,
    },
    {
      label: "T→I MRR@10",
      base: t2iBase?.["mrr@10"] ?? 0,
      fine: t2iFine?.["mrr@10"] ?? 0,
    },
    {
      label: "Görsel Hit@1",
      base: visBase?.["hit@1"] ?? 0,
      fine: visFine?.["hit@1"] ?? 0,
    },
    {
      label: "Mismatch AUC",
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
      title: "Text→Image Recall@1",
      value: formatPct(t2iFine?.["recall@1"] ?? t2iBase?.["recall@1"]),
      sub: r1Delta ? `+${r1Delta} puan artış (hedef/sonuç)` : "Zero-shot baseline",
      hero: true,
      icon: ArrowUpRight,
    },
    {
      title: "Mismatch ROC-AUC",
      value: (misFine?.roc_auc ?? misBase?.roc_auc ?? 0).toFixed(3),
      sub: `F1: ${(misFine?.best_f1 ?? misBase?.best_f1 ?? 0).toFixed(3)}`,
      hero: false,
      icon: Layers,
    },
    {
      title: "Görsel Arama Hit@1",
      value: formatPct(visFine?.["hit@1"] ?? visBase?.["hit@1"]),
      sub: `Precision@5: ${formatPct(visFine?.["precision@5"] ?? visBase?.["precision@5"])}`,
      hero: false,
      icon: Cpu,
    },
    {
      title: "Katalog Boyutu",
      value: (base?.catalog_size ?? fine?.catalog_size ?? 44419).toLocaleString("tr-TR"),
      sub: "SigLIP Base (768-dim FAISS)",
      hero: false,
      icon: CheckCircle2,
    },
  ];

  return (
    <div className="space-y-5">
      {/* Transparent data status banner */}
      <div
        className={cn(
          "flex flex-wrap items-center justify-between gap-3 rounded-2xl border px-4 py-3 text-xs",
          data.is_preview
            ? "border-amber-200 bg-amber-50/80 text-amber-900 dark:border-amber-800/60 dark:bg-amber-950/35 dark:text-amber-200"
            : "border-[#cce5d7] bg-[#eef7f2] text-[#175c39] dark:border-[#1f4732] dark:bg-[#13261c] dark:text-[#6fe0a4]"
        )}
      >
        <div className="flex items-center gap-2 font-medium">
          {data.is_preview ? (
            <Clock3 className="h-4 w-4 shrink-0" />
          ) : (
            <CheckCircle2 className="h-4 w-4 shrink-0" />
          )}
          <span>
            {data.is_preview
              ? "ÖNİZLEME DÜZENİ: Kaggle GPU çıktıları henüz indirilmedi — aşağıdaki değerler Aşama 2/3 JSON raporları geldiğinde otomatik gerçek skorlarla güncellenecektir."
              : "CANLI KAGGLE METRİKLERİ: outputs/ klasöründeki gerçek GPU değerlendirme raporları görüntüleniyor."}
          </span>
        </div>
        <span className="rounded-full bg-white/80 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider dark:bg-black/30">
          {data.is_preview ? "PREVIEW SCHEMA" : "VERIFIED RUN"}
        </span>
      </div>

      {/* Fernly-inspired 4-column KPI bento row */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((kpi) => {
          const Icon = kpi.icon;
          return (
            <div
              key={kpi.title}
              className={cn(
                "relative overflow-hidden rounded-3xl border p-5 transition-transform duration-200 hover:-translate-y-0.5",
                kpi.hero
                  ? "border-[#175c39] bg-[#1d7347] text-white shadow-lg shadow-[#1d7347]/20"
                  : "border-zinc-200/90 bg-white text-zinc-900 dark:border-zinc-800 dark:bg-[#141618] dark:text-white"
              )}
            >
              <div className="flex items-start justify-between">
                <span
                  className={cn(
                    "text-[11px] font-semibold uppercase tracking-[0.14em]",
                    kpi.hero ? "text-white/75" : "text-zinc-500 dark:text-zinc-400"
                  )}
                >
                  {kpi.title}
                </span>
                <span
                  className={cn(
                    "flex h-8 w-8 items-center justify-center rounded-full border",
                    kpi.hero
                      ? "border-white/25 bg-white/10 text-white"
                      : "border-zinc-200 bg-zinc-50 text-zinc-600 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300"
                  )}
                >
                  <Icon className="h-4 w-4" />
                </span>
              </div>
              <div className="mt-4 font-display text-3xl font-bold tabular-nums tracking-tight">
                {kpi.value}
              </div>
              <p
                className={cn(
                  "mt-1.5 text-xs font-medium",
                  kpi.hero ? "text-white/80" : "text-zinc-500 dark:text-zinc-400"
                )}
              >
                {kpi.sub}
              </p>
            </div>
          );
        })}
      </div>

      {/* Asymmetric Monochrome Bento Comparison + Training Curve */}
      <div className="grid gap-4 lg:grid-cols-12">
        {/* Striped-vs-solid comparison chart */}
        <div className="rounded-3xl border border-zinc-200/90 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-zinc-400">
                Öncesi / Sonrası
              </p>
              <h3 className="mt-1 font-display text-lg font-bold text-zinc-900 dark:text-white">
                Zero-Shot SigLIP vs Fine-Tuned
              </h3>
            </div>
            <div className="flex items-center gap-4 text-xs text-zinc-500 dark:text-zinc-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="hatch-baseline inline-block h-3 w-3 rounded border border-zinc-300 dark:border-zinc-600" />
                Baseline
              </span>
              {fine && (
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-3 w-3 rounded bg-[#1d7347]" />
                  Fine-Tuned
                </span>
              )}
            </div>
          </div>

          <div className="mt-6 grid grid-cols-3 gap-4 sm:grid-cols-6">
            {comparisons.map((item) => (
              <div key={item.label} className="flex flex-col items-center">
                <div className="flex h-44 w-full items-end justify-center gap-1.5">
                  <motion.div
                    initial={{ height: 0 }}
                    animate={{ height: `${Math.max(item.base * 100, 4)}%` }}
                    transition={{ duration: 0.55, ease: "easeOut" }}
                    className={cn(
                      "rounded-t-md border",
                      fine
                        ? "hatch-baseline w-4 border-zinc-300/80 dark:border-zinc-700"
                        : "w-7 border-[#175c39] bg-[#1d7347] dark:bg-[#2a9d63]"
                    )}
                    title={`Baseline: ${formatPct(item.base)}`}
                  />
                  {fine && (
                    <motion.div
                      initial={{ height: 0 }}
                      animate={{ height: `${Math.max(item.fine * 100, 4)}%` }}
                      transition={{ duration: 0.65, ease: "easeOut" }}
                      className="w-4 rounded-t-md bg-[#1d7347] dark:bg-[#2a9d63]"
                      title={`Fine-Tuned: ${formatPct(item.fine)}`}
                    />
                  )}
                </div>
                <span className="mt-2.5 text-center text-[11px] font-medium leading-tight text-zinc-600 dark:text-zinc-400">
                  {item.label}
                </span>
                <span className="mt-0.5 text-[11px] font-bold tabular-nums text-zinc-900 dark:text-zinc-100">
                  {formatPct(fine ? item.fine : item.base, 1)}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Training epoch history card */}
        <div className="rounded-3xl border border-zinc-200/90 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618] lg:col-span-5">
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-zinc-400">
            Aşama 3 Eğitim
          </p>
          <h3 className="mt-1 font-display text-lg font-bold text-zinc-900 dark:text-white">
            Contrastive Fine-Tuning Özeti
          </h3>
          {(data.training_history ?? []).length > 0 ? (
            <div className="mt-4 space-y-3">
              {(data.training_history ?? []).map((ep) => (
                <div
                  key={ep.epoch}
                  className="flex items-center justify-between rounded-2xl border border-zinc-200/80 bg-[#f7f8f8] px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/70"
                >
                  <div>
                    <span className="text-xs font-bold text-zinc-900 dark:text-white">
                      Epoch {ep.epoch}
                    </span>
                    <p className="text-[11px] text-zinc-500 dark:text-zinc-400 tabular-nums">
                      Loss: {ep.train_loss.toFixed(2)} · MRR@10:{" "}
                      {ep.val_text_to_image["mrr@10"].toFixed(3)}
                    </p>
                  </div>
                  <div className="text-right">
                    <span className="inline-flex rounded-full bg-[#eef7f2] px-2.5 py-0.5 text-xs font-bold tabular-nums text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]">
                      R@1 {formatPct(ep.val_text_to_image["recall@1"])}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="mt-4 rounded-2xl border border-dashed border-zinc-200 bg-[#f7f8f8] p-4 text-xs leading-relaxed text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900/50 dark:text-zinc-400">
              <p className="font-semibold text-zinc-900 dark:text-zinc-200">
                Gerçek Baseline Doğrulandı — Fine-Tuning Bekliyor
              </p>
              <p className="mt-1">
                Aşama 3 (<code className="font-mono text-[11px]">03_finetune_siglip_contrastive</code>)
                Kaggle T4 x2 üzerinde çalıştırıldığında epoch kaybı ve Before/After artış barları
                otomatik olarak burada belirecektir.
              </p>
            </div>
          )}

          <div className="mt-4 rounded-2xl border border-dashed border-zinc-200 p-3.5 text-xs leading-relaxed text-zinc-600 dark:border-zinc-800 dark:text-zinc-400">
            <span className="font-semibold text-zinc-900 dark:text-zinc-200">
              Seçici Katman Eğitimi:
            </span>{" "}
            Üst {fine?.training_config?.unfreeze_top_layers ?? 3} vision &amp; text transformer
            katmanı + head/logit ölçeği FP16 ile T4 x2 GPU üzerinde eğitilir (etkin batch{" "}
            {fine?.training_config?.effective_batch_size ?? 128}).
          </div>
        </div>
      </div>
    </div>
  );
}
