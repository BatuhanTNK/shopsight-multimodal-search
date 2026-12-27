import React, { useRef, useState } from "react";
import { Camera, Search, SlidersHorizontal, X } from "lucide-react";
import { cn } from "../../lib/utils";
import type { SearchMode } from "../../types";

export interface AttachedMedia {
  label: string;
  previewUrl: string;
  sampleProductId?: string;
  imageBase64?: string;
  imageEmbedding?: number[];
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
  onClear?: () => void;
  loading?: boolean;
  placeholder?: string;
}

export function LiquidMultimodalInput({
  queryText,
  onQueryTextChange,
  onModeChange,
  alpha,
  onAlphaChange,
  attachment,
  onAttachmentChange,
  onSubmit,
  onClear,
  loading = false,
  placeholder = "Ne arıyorsun? Örn: siyah cüzdan, bluetooth kulaklık, kahve makinesi, kırmızı elbise...",
}: LiquidMultimodalInputProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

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
        onModeChange(queryText.trim() ? "hybrid" : "visual");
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

  const hasContent = queryText.trim().length > 0 || attachment !== null;

  return (
    <div className="w-full space-y-2">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={cn(
          "relative flex items-center gap-2 rounded-2xl border bg-white p-2 shadow-sm transition-all dark:bg-[#141618]",
          dragging
            ? "border-[#1d7347] ring-4 ring-[#1d7347]/15"
            : "border-zinc-200/90 focus-within:border-[#1d7347]/60 focus-within:ring-4 focus-within:ring-[#1d7347]/10 dark:border-zinc-800 dark:focus-within:border-[#2a9d63]/70"
        )}
      >
        {/* Drag overlay */}
        {dragging && (
          <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center rounded-2xl bg-[#eef7f2]/95 text-sm font-semibold text-[#175c39] dark:bg-[#13261c]/95 dark:text-[#6fe0a4]">
            Fotoğrafı buraya bırak
          </div>
        )}

        {/* Hidden file input */}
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

        {/* Upload photo icon button */}
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          title="Fotoğraf yükleyerek ara"
          aria-label="Fotoğraf yükleyerek ara"
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-zinc-100 text-zinc-600 transition hover:bg-[#eef7f2] hover:text-[#1d7347] dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-[#13261c] dark:hover:text-[#6fe0a4]"
        >
          <Camera className="h-4.5 w-4.5" />
        </button>

        {/* Inline attached photo pill */}
        {attachment && (
          <div className="flex shrink-0 items-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 p-1 pr-2 dark:border-zinc-700 dark:bg-zinc-900">
            <img
              src={attachment.previewUrl}
              alt={attachment.label}
              className="h-7 w-7 rounded-lg bg-white object-contain"
            />
            <span className="hidden max-w-[120px] truncate text-xs font-medium text-zinc-700 dark:text-zinc-200 sm:inline">
              Görsel
            </span>
            <button
              type="button"
              aria-label="Görseli kaldır"
              onClick={() => {
                onAttachmentChange(null);
                onModeChange("text");
              }}
              className="flex h-4 w-4 items-center justify-center rounded-full text-zinc-400 transition hover:bg-zinc-200 hover:text-zinc-700 dark:hover:bg-zinc-700 dark:hover:text-zinc-100"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}

        {/* Single-row clean search input */}
        <div className="relative flex min-w-0 flex-1 items-center">
          <Search className="pointer-events-none mr-2 hidden h-4 w-4 shrink-0 text-zinc-400 sm:block" />
          <input
            type="text"
            value={queryText}
            onChange={(e) => {
              const val = e.target.value;
              onQueryTextChange(val);
              if (attachment) onModeChange(val.trim() ? "hybrid" : "visual");
              else onModeChange("text");
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                onSubmit();
              }
            }}
            placeholder={attachment ? "İstersen renk veya stil ekle..." : placeholder}
            className="w-full min-w-0 bg-transparent py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:outline-none dark:text-zinc-100 dark:placeholder:text-zinc-500"
          />
        </div>

        {/* Clear button */}
        {hasContent && onClear && (
          <button
            type="button"
            onClick={onClear}
            aria-label="Aramayı temizle"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-zinc-400 transition hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
          >
            <X className="h-4 w-4" />
          </button>
        )}

        {/* Clean primary search button */}
        <button
          type="button"
          onClick={onSubmit}
          disabled={loading}
          className="inline-flex h-10 shrink-0 items-center justify-center rounded-xl bg-[#1d7347] px-5 text-sm font-semibold text-white transition hover:bg-[#175c39] disabled:opacity-60"
        >
          {loading ? (
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />
          ) : (
            "Ara"
          )}
        </button>
      </div>

      {/* Show balance slider ONLY when user combines BOTH a photo and text */}
      {attachment && queryText.trim().length > 0 && (
        <div className="flex items-center justify-end gap-2.5 px-2 text-xs text-zinc-500 dark:text-zinc-400">
          <SlidersHorizontal className="h-3.5 w-3.5 text-[#1d7347]" />
          <span>Görsel %{Math.round(alpha * 100)}</span>
          <input
            type="range"
            min={0.15}
            max={0.85}
            step={0.05}
            value={alpha}
            onChange={(e) => onAlphaChange(parseFloat(e.target.value))}
            className="h-1 w-24 cursor-pointer accent-[#1d7347]"
            aria-label="Görsel ve metin dengesi"
          />
          <span>Metin %{Math.round((1 - alpha) * 100)}</span>
        </div>
      )}
    </div>
  );
}
