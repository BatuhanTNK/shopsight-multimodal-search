import React, { useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ArrowUp, ImagePlus, SlidersHorizontal, Sparkles, X, Eye, Type } from "lucide-react";
import { cn } from "../../lib/utils";
import type { SearchMode } from "../../types";

export interface AttachedMedia {
  label: string;
  previewUrl: string;
  sampleProductId?: string;
  imageBase64?: string;
}

interface LiquidMultimodalInputProps {
  queryText: string;
  onQueryTextChange: (val: string) => void;
  mode: SearchMode;
  onModeChange: (mode: SearchMode) => void;
  alpha: number;
  onAlphaChange: (val: number) => void;
  attachment: AttachedMedia | null;
  onAttachmentChange: (media: AttachedMedia | null) => void;
  onSubmit: () => void;
  loading?: boolean;
  placeholder?: string;
}

const MODE_OPTIONS: { id: SearchMode; label: string; icon: React.ReactNode }[] = [
  { id: "hybrid", label: "Hibrit", icon: <Sparkles className="h-3.5 w-3.5" /> },
  { id: "visual", label: "Görsel", icon: <Eye className="h-3.5 w-3.5" /> },
  { id: "text", label: "Metin", icon: <Type className="h-3.5 w-3.5" /> },
];

export function LiquidMultimodalInput({
  queryText,
  onQueryTextChange,
  mode,
  onModeChange,
  alpha,
  onAlphaChange,
  attachment,
  onAttachmentChange,
  onSubmit,
  loading = false,
  placeholder = "Bir ürün fotoğrafı bırak veya doğal dilde ara... (örn: lacivert erkek gömlek)",
}: LiquidMultimodalInputProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [focused, setFocused] = useState(false);

  const handleFile = (file: File) => {
    if (!file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === "string" ? reader.result : "";
      if (result) {
        onAttachmentChange({
          label: file.name,
          previewUrl: result,
          imageBase64: result,
        });
        if (mode === "text") onModeChange("hybrid");
      }
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      onSubmit();
    }
  };

  const canSubmit = !loading && (queryText.trim().length > 0 || attachment !== null);

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      className={cn(
        "liquid-shell relative rounded-3xl border bg-white/95 p-3.5 backdrop-blur-md transition-all duration-200 dark:bg-[#141618]/95",
        dragging || focused
          ? "liquid-shell-active border-[#1d7347]/60"
          : "border-zinc-200/90 dark:border-zinc-800"
      )}
    >
      {/* Drag overlay */}
      <AnimatePresence>
        {dragging && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center rounded-3xl border-2 border-dashed border-[#1d7347] bg-[#eef7f2]/90 dark:bg-[#13261c]/90"
          >
            <div className="flex items-center gap-2.5 text-sm font-semibold text-[#1d7347] dark:text-[#5ad494]">
              <ImagePlus className="h-5 w-5" />
              <span>Ürün fotoğrafını buraya bırak</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Removable attachment pill (PromptBox-inspired) */}
      <AnimatePresence>
        {attachment && (
          <motion.div
            initial={{ opacity: 0, y: -6, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.96 }}
            className="mb-2.5 flex flex-wrap items-center gap-2"
          >
            <div className="inline-flex items-center gap-2 rounded-2xl border border-zinc-200 bg-zinc-50 p-1.5 pr-2.5 shadow-sm dark:border-zinc-700 dark:bg-zinc-900">
              <img
                src={attachment.previewUrl}
                alt={attachment.label}
                className="h-8 w-8 rounded-xl object-cover"
              />
              <div className="max-w-[200px] truncate text-xs font-medium text-zinc-800 dark:text-zinc-200">
                {attachment.label}
              </div>
              <button
                type="button"
                aria-label="Görseli kaldır"
                onClick={() => onAttachmentChange(null)}
                className="flex h-5 w-5 items-center justify-center rounded-full bg-zinc-200/80 text-zinc-600 transition hover:bg-zinc-300 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Growing textarea */}
      <textarea
        rows={2}
        value={queryText}
        onChange={(e) => onQueryTextChange(e.target.value)}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        className="w-full resize-none bg-transparent px-1.5 py-1 text-[15px] leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:outline-none dark:text-zinc-100 dark:placeholder:text-zinc-500"
      />

      {/* Composer toolbar */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-zinc-100 pt-2.5 dark:border-zinc-800/80">
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-full border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-700 transition hover:border-zinc-300 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800"
          >
            <ImagePlus className="h-3.5 w-3.5" />
            <span>Görsel Ekle</span>
          </button>

          {/* Segmented mode selector */}
          <div className="inline-flex items-center rounded-full border border-zinc-200/80 bg-zinc-100/80 p-0.5 dark:border-zinc-800 dark:bg-zinc-900">
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onModeChange(opt.id)}
                className={cn(
                  "inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium transition-all",
                  mode === opt.id
                    ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-white"
                    : "text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200"
                )}
              >
                {opt.icon}
                <span>{opt.label}</span>
              </button>
            ))}
          </div>

          {/* Hybrid alpha weight control */}
          {mode === "hybrid" && attachment && (
            <div className="inline-flex items-center gap-2 rounded-full border border-zinc-200/80 bg-zinc-50 px-3 py-1 text-[11px] font-medium text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300">
              <SlidersHorizontal className="h-3 w-3 text-[#1d7347]" />
              <span>Görsel %{Math.round(alpha * 100)}</span>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={alpha}
                onChange={(e) => onAlphaChange(parseFloat(e.target.value))}
                className="h-1 w-16 cursor-pointer accent-[#1d7347]"
                aria-label="Görsel ve metin ağırlığı"
              />
              <span>Metin %{Math.round((1 - alpha) * 100)}</span>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onSubmit}
          disabled={!canSubmit}
          aria-label="Aramayı başlat"
          className={cn(
            "inline-flex h-9 w-9 items-center justify-center rounded-full transition-all duration-150",
            canSubmit
              ? "bg-zinc-900 text-white shadow-sm hover:scale-105 hover:bg-[#1d7347] dark:bg-white dark:text-zinc-900 dark:hover:bg-[#5ad494]"
              : "cursor-not-allowed bg-zinc-200 text-zinc-400 dark:bg-zinc-800 dark:text-zinc-600"
          )}
        >
          {loading ? (
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent" />
          ) : (
            <ArrowUp className="h-4 w-4 stroke-[2.5]" />
          )}
        </button>
      </div>
    </div>
  );
}
