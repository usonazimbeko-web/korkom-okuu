// Кыргыз кебин таануучу модель өзүнчө агымда (Web Worker) иштейт: микрофон жана экран токтобойт.
// Модель: nineninesix/kyrgyz-whisper-small (Apache-2.0), ONNX 8 бит, ./kyw/ папкасында.
import { pipeline, env } from './transformers.min.js';

const here = new URL('./', import.meta.url).href;
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = here;
env.useBrowserCache = true; // биринчи жүктөөдөн кийин модель браузердин кэшинде сакталат
env.backends.onnx.wasm.wasmPaths = here;
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;

const MODEL_BYTES = 252e6;
let pipe = null;
let loading = null;

function load() {
  if (pipe) return Promise.resolve();
  if (loading) return loading;
  const files = new Map();
  loading = pipeline('automatic-speech-recognition', 'kyw', {
    dtype: 'q8',
    device: 'wasm', // текшерилди: WebGPU 8 бит модель менен жайыраак
    progress_callback: (p) => {
      if (p.status === 'progress' && p.file) {
        files.set(p.file, p.loaded || 0);
        let sum = 0;
        for (const v of files.values()) sum += v;
        self.postMessage({ type: 'progress', value: Math.min(0.99, sum / MODEL_BYTES) });
      }
    },
  }).then((p) => {
    pipe = p;
    self.postMessage({ type: 'progress', value: 1 });
  }).catch((e) => {
    loading = null;
    throw e;
  });
  return loading;
}

/** Модель «илинип» бир сөздү кайталаса (тынчтыкта болот), ал текстти таштайбыз. */
function dropLoops(t) {
  const w = t.toLowerCase().split(/[\s.,!?]+/).filter(Boolean);
  if (w.length >= 8 && new Set(w).size / w.length < 0.3) return '';
  return t;
}

self.onmessage = async (e) => {
  const { id, type, samples } = e.data;
  try {
    if (type === 'load') {
      await load();
      self.postMessage({ id, ok: true, threads: env.backends.onnx.wasm.numThreads });
    } else if (type === 'chunk') {
      await load();
      // «kk» → <|ky|> белгиси (generation_config.json'до байланган; transformers.js кыргыз кодун билбейт).
      const sec = samples.length / 16000;
      const out = await pipe(samples, {
        language: 'kk',
        task: 'transcribe',
        max_new_tokens: Math.min(220, Math.ceil(sec * 12) + 10), // кыргызча ~10 белги/сек: андан ашык — «илинүү»
        no_repeat_ngram_size: 4,
      });
      self.postMessage({ id, ok: true, text: dropLoops((out.text || '').trim()) });
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
