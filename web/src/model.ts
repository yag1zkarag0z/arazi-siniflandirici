import { env, InferenceSession, Tensor } from "onnxruntime-web/wasm";
import wasmPath from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url";
import wasmModulePath from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url";
import modelData from "./model-data.json";
import { centerSquare } from "./sampling";

export type Prediction = { label: string; score: number };

const size = modelData.imageSize;
const plane = size * size;
let sessionPromise: Promise<InferenceSession> | undefined;

export function loadSession(): Promise<InferenceSession> {
  if (!sessionPromise) {
    env.wasm.numThreads = 1;
    env.wasm.wasmPaths = {
      wasm: new URL(wasmPath, window.location.href).href,
      mjs: new URL(wasmModulePath, window.location.href).href,
    };
    sessionPromise = InferenceSession.create(`${import.meta.env.BASE_URL}model/eurosat.onnx?v=${modelData.modelVersion}`, {
      executionProviders: ["wasm"],
    }).catch((error: unknown) => {
      sessionPromise = undefined;
      throw error;
    });
  }
  return sessionPromise;
}

async function imageTensor(url: string): Promise<Tensor> {
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    throw new Error("Görüntü okunamadı. JPG, PNG veya WebP olarak tekrar dene.");
  }

  const { naturalWidth: width, naturalHeight: height } = image;
  if (!width || !height || width * height > 16_000_000) {
    throw new Error("En fazla 16 megapiksellik görüntüler destekleniyor.");
  }

  const rgba = centerSquare(image, size);
  const rgb = new Float32Array(plane * 3);
  const low = [255, 255, 255];
  const high = [0, 0, 0];
  let opaquePixels = 0;
  for (let pixel = 0; pixel < plane; pixel++) {
    const offset = pixel * 4;
    const alpha = rgba[offset + 3] / 255;
    if (alpha >= 0.95) opaquePixels++;
    for (let channel = 0; channel < 3; channel++) {
      const value = rgba[offset + channel];
      if (alpha >= 0.95) {
        low[channel] = Math.min(low[channel], value);
        high[channel] = Math.max(high[channel], value);
      }
      rgb[channel * plane + pixel] = (value / 127.5 - 1) * alpha;
    }
  }
  if (opaquePixels < plane * 0.9) {
    throw new Error("Orta karede saydam alan fazla. Görüntüyü kırpıp yeniden yükle.");
  }
  if (high.every((value, channel) => value - low[channel] <= 2)) {
    throw new Error("Orta kare neredeyse tek renk. Arazi dokusu görünen bir kesit yükle.");
  }
  return new Tensor("float32", rgb, [1, 3, size, size]);
}

export async function predict(session: InferenceSession, url: string): Promise<Prediction[]> {
  const image = await imageTensor(url);
  const result = await session.run({ image });
  const domainCutoff: number | null = modelData.domainCutoff;
  if (domainCutoff !== null && Number(result.domain_logit.data[0]) < domainCutoff) {
    throw new Error("Bu görüntü uydu kesitine yeterince benzemiyor. Üstten çekilmiş bir uydu kesiti dene.");
  }
  const logits = result.logits.data as Float32Array;
  const maxLogit = Math.max(...logits);
  const weights = Array.from(logits, (value) => Math.exp((value - maxLogit) / modelData.temperature));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights
    .map((weight, index) => ({ label: modelData.classes[index], score: weight / total }))
    .sort((first, second) => second.score - first.score)
    .slice(0, 3);
}
