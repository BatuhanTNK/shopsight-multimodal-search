import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";
import { cn, formatPct } from "../../lib/utils";
import type { MismatchResponse } from "../../types";

interface MismatchGaugeProps {
  result: MismatchResponse;
}

const VERDICT_META = {
  MATCH: {
    label: "Uyumlu İlan",
    color: "#1d7347",
    bg: "bg-[#eef7f2] text-[#175c39] dark:bg-[#13261c] dark:text-[#6fe0a4]",
    icon: ShieldCheck,
  },
  BORDERLINE: {
    label: "Şüpheli — İncele",
    color: "#b45309",
    bg: "bg-amber-50 text-amber-800 dark:bg-amber-950/50 dark:text-amber-300",
    icon: ShieldQuestion,
  },
  MISMATCH: {
    label: "Uyumsuz İlan",
    color: "#be123c",
    bg: "bg-rose-50 text-rose-800 dark:bg-rose-950/50 dark:text-rose-300",
    icon: ShieldAlert,
  },
};

export function MismatchGauge({ result }: MismatchGaugeProps) {
  const meta = VERDICT_META[result.verdict];
  const Icon = meta.icon;

  const radius = 58;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - Math.min(Math.max(result.alignment_score, 0), 1));

  const signals = [
    { key: "Anlam Benzerliği", ...result.signals.semantic },
    { key: "Kategori Uyumu", ...result.signals.category },
    { key: "Renk Uyumu", ...result.signals.colour },
  ];

  return (
    <div className="rounded-3xl border border-zinc-200/80 bg-white p-6 dark:border-zinc-800 dark:bg-[#141618]">
      <div className="flex flex-col items-center gap-6 sm:flex-row">
        <div className="relative flex h-36 w-36 shrink-0 items-center justify-center">
          <svg className="h-36 w-36 -rotate-90" viewBox="0 0 140 140">
            <circle
              cx="70"
              cy="70"
              r={radius}
              fill="none"
              stroke="currentColor"
              strokeWidth="10"
              className="text-zinc-100 dark:text-zinc-800"
            />
            <circle
              cx="70"
              cy="70"
              r={radius}
              fill="none"
              stroke={meta.color}
              strokeWidth="10"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
              style={{ transition: "stroke-dashoffset 450ms ease, stroke 250ms ease" }}
            />
          </svg>
          <div className="absolute flex flex-col items-center">
            <span className="font-display text-3xl font-bold tabular-nums text-zinc-900 dark:text-white">
              {formatPct(result.alignment_score, 0)}
            </span>
            <span className="text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
              Uyum
            </span>
          </div>
        </div>

        <div className="flex-1 space-y-2.5 text-center sm:text-left">
          <span
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold",
              meta.bg
            )}
          >
            <Icon className="h-4 w-4" />
            {meta.label}
          </span>
          <p className="text-sm leading-relaxed text-zinc-600 dark:text-zinc-300">
            {result.summary}
          </p>
        </div>
      </div>

      <div className="mt-6 space-y-4 border-t border-zinc-100 pt-5 dark:border-zinc-800">
        {signals.map((sig) => (
          <div key={sig.key} className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-zinc-800 dark:text-zinc-200">{sig.key}</span>
              <span className="font-bold tabular-nums text-zinc-900 dark:text-white">
                {formatPct(sig.score, 0)}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
              <div
                className="h-full rounded-full transition-all duration-500 ease-out"
                style={{
                  width: `${Math.round(sig.score * 100)}%`,
                  backgroundColor:
                    sig.score >= 0.7 ? "#1d7347" : sig.score >= 0.4 ? "#d97706" : "#be123c",
                }}
              />
            </div>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">{sig.note}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
