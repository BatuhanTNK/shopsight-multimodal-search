import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";
import { cn, formatPct } from "../../lib/utils";
import type { MismatchResponse } from "../../types";

interface MismatchGaugeProps {
  result: MismatchResponse;
}

const VERDICT_META = {
  MATCH: {
    label: "UYUMLU — YAYINA HAZIR",
    color: "#1d7347",
    bg: "bg-[#eef7f2] text-[#175c39] border-[#cce5d7] dark:bg-[#13261c] dark:text-[#6fe0a4] dark:border-[#1f4732]",
    icon: ShieldCheck,
  },
  BORDERLINE: {
    label: "SINIRDA — İNCELEME ÖNERİLİR",
    color: "#b45309",
    bg: "bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/50 dark:text-amber-300 dark:border-amber-800/60",
    icon: ShieldQuestion,
  },
  MISMATCH: {
    label: "UYUMSUZ — RİSKLİ İLAN",
    color: "#be123c",
    bg: "bg-rose-50 text-rose-800 border-rose-200 dark:bg-rose-950/50 dark:text-rose-300 dark:border-rose-800/60",
    icon: ShieldAlert,
  },
};

export function MismatchGauge({ result }: MismatchGaugeProps) {
  const meta = VERDICT_META[result.verdict];
  const Icon = meta.icon;

  const radius = 64;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - Math.min(Math.max(result.alignment_score, 0), 1));

  const signals = [
    { key: "Anlamsal Uyum (SigLIP)", ...result.signals.semantic },
    { key: "Kategori / Tip Sinyali", ...result.signals.category },
    { key: "Renk Tutarlılığı", ...result.signals.colour },
  ];

  return (
    <div className="rounded-3xl border border-zinc-200/90 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618]">
      <div className="flex flex-col items-center gap-6 sm:flex-row">
        {/* Radial alignment gauge (Fernly-inspired) */}
        <div className="relative flex h-44 w-44 shrink-0 items-center justify-center">
          <svg className="h-44 w-44 -rotate-90" viewBox="0 0 160 160">
            <circle
              cx="80"
              cy="80"
              r={radius}
              fill="none"
              stroke="currentColor"
              strokeWidth="12"
              className="text-zinc-100 dark:text-zinc-800"
            />
            <circle
              cx="80"
              cy="80"
              r={radius}
              fill="none"
              stroke={meta.color}
              strokeWidth="12"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
              style={{ transition: "stroke-dashoffset 450ms cubic-bezier(0.22, 1, 0.36, 1), stroke 250ms ease" }}
            />
          </svg>
          <div className="absolute flex flex-col items-center text-center">
            <span className="font-display text-3xl font-bold tabular-nums text-zinc-900 dark:text-white">
              {formatPct(result.alignment_score, 0)}
            </span>
            <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
              Uyum Skoru
            </span>
          </div>
        </div>

        <div className="flex-1 space-y-3 text-center sm:text-left">
          <span
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold tracking-wider",
              meta.bg
            )}
          >
            <Icon className="h-3.5 w-3.5" />
            {meta.label}
          </span>
          <p className="text-sm leading-relaxed text-zinc-700 dark:text-zinc-300">
            {result.summary}
          </p>
          <div className="flex flex-wrap items-center justify-center gap-3 text-xs text-zinc-500 dark:text-zinc-400 sm:justify-start">
            <span className="rounded-lg bg-zinc-100 px-2.5 py-1 font-medium tabular-nums dark:bg-zinc-900">
              Eşik: {formatPct(result.threshold, 0)}
            </span>
            <span className="rounded-lg bg-zinc-100 px-2.5 py-1 font-medium tabular-nums dark:bg-zinc-900">
              Kosinüs: {result.cosine_similarity.toFixed(2)}
            </span>
            <span className="rounded-lg bg-zinc-100 px-2.5 py-1 font-medium dark:bg-zinc-900">
              Gerçek Tip: {result.product.articleType || "—"}
            </span>
          </div>
        </div>
      </div>

      {/* Diagnostic signal rows */}
      <div className="mt-6 grid gap-3 sm:grid-cols-3">
        {signals.map((sig) => (
          <div
            key={sig.key}
            className="rounded-2xl border border-zinc-200/80 bg-[#f7f8f8] p-3.5 dark:border-zinc-800 dark:bg-zinc-900/70"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
                {sig.key}
              </span>
              <span className="font-display text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                {formatPct(sig.score, 0)}
              </span>
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
              <div
                className="h-full rounded-full transition-all duration-500 ease-out"
                style={{
                  width: `${Math.round(sig.score * 100)}%`,
                  backgroundColor:
                    sig.score >= 0.7 ? "#1d7347" : sig.score >= 0.4 ? "#d97706" : "#be123c",
                }}
              />
            </div>
            <p className="mt-2 text-xs leading-snug text-zinc-600 dark:text-zinc-400">{sig.note}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
