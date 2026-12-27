/**
 * Zero-GPU In-Browser SigLIP Vision Encoder (strictly CPU WebAssembly `device: "wasm"`).
 *
 * Explicitly disables WebGPU / GPU execution so the user's GPU stays at 0%.
 * Downloads the quantized `q4` ONNX vision weights (~60 MB) once into browser Cache
 * Storage on first photo upload; subsequent uploads run in ~0.5–1.5s purely on CPU.
 */

import { AutoProcessor, RawImage, SiglipVisionModel, env } from "@huggingface/transformers";

const MODEL_ID = "Xenova/siglip-base-patch16-224";
const VISION_DTYPE = "q4";

env.allowLocalModels = false;
env.useBrowserCache = true;

type ProgressHandler = (pct: number, status: string) => void;

interface LoadedRuntime {
  processor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>>;
  visionModel: Awaited<ReturnType<typeof SiglipVisionModel.from_pretrained>>;
}

let runtimePromise: Promise<LoadedRuntime> | null = null;
let activeProgressHandler: ProgressHandler | null = null;

function handleTransformersProgress(info: {
  status?: string;
  progress?: number;
  file?: string;
}) {
  if (!activeProgressHandler) return;
  if (info.status === "progress" && typeof info.progress === "number") {
    const pct = Math.max(0, Math.min(100, Math.round(info.progress)));
    activeProgressHandler(pct, `Görsel AI modeli indiriliyor (%${pct}) · Sadece CPU (WASM)`);
  } else if (info.status === "initiate") {
    activeProgressHandler(5, "Görsel AI modeli hazırlanıyor · Sadece CPU (WASM)");
  } else if (info.status === "done" || info.status === "ready") {
    activeProgressHandler(95, "Görsel AI modeli hazırlandı, fotoğraf analiz ediliyor...");
  }
}

async function ensureRuntime(onProgress?: ProgressHandler): Promise<LoadedRuntime> {
  if (onProgress) activeProgressHandler = onProgress;
  if (!runtimePromise) {
    runtimePromise = (async () => {
      onProgress?.(5, "Görsel AI modeli hazırlanıyor · Sadece CPU (WASM)");
      const [processor, visionModel] = await Promise.all([
        AutoProcessor.from_pretrained(MODEL_ID),
        SiglipVisionModel.from_pretrained(MODEL_ID, {
          dtype: VISION_DTYPE,
          device: "wasm", // Strictly CPU-only WebAssembly; never GPU/WebGPU
          progress_callback: handleTransformersProgress,
        }),
      ]);
      return { processor, visionModel };
    })().catch((err) => {
      runtimePromise = null;
      throw err;
    });
  }
  const rt = await runtimePromise;
  activeProgressHandler = null;
  return rt;
}

function l2Normalize(raw: ArrayLike<number>): number[] {
  let sum = 0;
  for (let i = 0; i < raw.length; i++) sum += raw[i] * raw[i];
  const denom = Math.max(Math.sqrt(sum), 1e-12);
  const out = new Array<number>(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw[i] / denom;
  return out;
}

export function isBrowserSiglipLoaded(): boolean {
  return runtimePromise !== null;
}

export async function encodeUploadedImageWithSigLIP(
  dataUrl: string,
  onProgress?: ProgressHandler
): Promise<number[]> {
  const { processor, visionModel } = await ensureRuntime(onProgress);
  onProgress?.(98, "Fotoğraf analiz ediliyor (SigLIP-768 · CPU)...");
  const image = await RawImage.fromURL(dataUrl);
  const inputs = await processor(image);
  const out = await visionModel(inputs);
  const pooler = out.pooler_output.data as Float32Array;
  return l2Normalize(pooler);
}
