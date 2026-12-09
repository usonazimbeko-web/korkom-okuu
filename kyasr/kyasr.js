// Кыргыз кебин браузердин ичинде таануу (сервер жок, жазуу эч жакка жөнөтүлбөйт).
//
// Окуп жатканда эле жазуу тыныгуулар боюнча ≤12 сек бөлүктөргө бөлүнүп, фондо таанылат:
// «Бүттү» басылгандан кийин акыркы бөлүк гана калат.
// Модель кыска сүйлөмдөргө үйрөтүлгөн: 20 сек жана узун бөлүктөрдө сөздөр жоголот (текшерилди).

const SR = 16000;
const MAX_SEC = 12;
const MIN_SEC = 5; // ушундан кыска бөлүк кесилбейт (модель 30 сек терезени баары бир эсептейт)
const CACHE_PROBE = 'kyw/onnx/decoder_model_merged_quantized.onnx_data_3';

let worker = null;
let seq = 0;
const waiting = new Map();
let onLoadProgress = null;
let loaded = false;
let loadPromise = null;

function getWorker() {
  if (worker) return worker;
  worker = new Worker(new URL('./kyasr_worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'progress') {
      onLoadProgress?.(m.value);
      return;
    }
    const w = waiting.get(m.id);
    if (!w) return;
    waiting.delete(m.id);
    m.ok ? w.resolve(m) : w.reject(new Error(m.error));
  };
  worker.onerror = (e) => {
    for (const w of waiting.values()) w.reject(new Error(e.message || 'worker error'));
    waiting.clear();
  };
  return worker;
}

function call(type, samples) {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject });
    getWorker().postMessage({ id, type, samples }, samples ? [samples.buffer] : []);
  });
}

/** Браузер моделди иштете алабы. */
export function supported() {
  return typeof WebAssembly === 'object' && typeof Worker === 'function';
}

/** Модель жүктөлүп, колдонууга даярбы. */
export function ready() {
  return loaded;
}

/** Модель мурун жүктөлүп, браузердин кэшинде барбы (интернетсиз иштейт). */
export async function cached() {
  try {
    const c = await caches.open('transformers-cache');
    return !!(await c.match(new URL(CACHE_PROBE, import.meta.url).href));
  } catch (_) {
    return false;
  }
}

/** Көп агымдуу режим (тезирээк) иштейби. */
export function fast() {
  return !!self.crossOriginIsolated;
}

/** Моделди жүктөйт (~250 МБ, бир жолу). onProgress(0..1). */
export function load(onProgress) {
  if (onProgress) onLoadProgress = onProgress;
  if (loaded) return Promise.resolve(true);
  if (!loadPromise) {
    loadPromise = call('load').then(() => {
      loaded = true;
      return true;
    }).catch((e) => {
      loadPromise = null;
      throw e;
    });
  }
  return loadPromise;
}

function resample(x, sr) {
  // Көчүрмө сөзсүз: браузер микрофондун буферин кийинки бөлүк үчүн кайра колдонот.
  if (sr === SR) return Float32Array.from(x);
  const n = Math.floor((x.length * SR) / sr);
  const out = new Float32Array(n);
  const k = sr / SR;
  for (let i = 0; i < n; i++) {
    const p = i * k;
    const a = Math.floor(p);
    const b = Math.min(a + 1, x.length - 1);
    out[i] = x[a] + (x[b] - x[a]) * (p - a);
  }
  return out;
}

function frameRms(x, hop) {
  const n = Math.floor(x.length / hop);
  const rms = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = i * hop; j < (i + 1) * hop; j++) s += x[j] * x[j];
    rms[i] = Math.sqrt(s / hop);
  }
  return rms;
}

function threshold(rms) {
  const sorted = Array.from(rms).sort((a, b) => a - b);
  const n = sorted.length;
  const floor = sorted[Math.floor(n * 0.15)];
  const peak = sorted[Math.floor(n * 0.98)];
  // Тыныгуу: фондон 3 эсе катуу эмес жана эң катуу үндүн 2%ынан аз (тынч сөз жоголбошу үчүн төмөн чек).
  return Math.max(floor * 3, peak * 0.02, 0.0015);
}

/** Жазууну паузалар боюнча ≤maxSec бөлүктөргө бөлөт (тынч бөлүктөр ташталат). */
export function splitAtPauses(x, sr = SR, maxSec = MAX_SEC) {
  const hop = Math.round(sr * 0.03);
  const rms = frameRms(x, hop);
  const n = rms.length;
  if (n === 0) return [];
  const thr = threshold(rms);
  const speech = Array.from(rms, (v) => v > thr);
  const cuts = [];
  for (let i = 0; i < n; ) {
    if (!speech[i]) {
      let j = i;
      while (j < n && !speech[j]) j++;
      if (j - i >= 8) cuts.push(Math.floor((i + j) / 2));
      i = j;
    } else i++;
  }
  cuts.push(n);
  const maxF = Math.floor((maxSec * sr) / hop);
  const out = [];
  let start = 0;
  let last = 0;
  for (const c of cuts) {
    if (c - start > maxF) {
      if (last > start) {
        out.push([start, last]);
        start = last;
      }
      while (c - start > maxF * 1.5) {
        out.push([start, start + maxF]);
        start += maxF;
      }
    }
    last = c;
  }
  if (n > start) out.push([start, n]);
  const chunks = [];
  for (const [a, b] of out) {
    let any = false;
    for (let i = a; i < b && !any; i++) any = speech[i];
    if (any && b - a >= 10) chunks.push(x.slice(a * hop, Math.min(x.length, b * hop)));
  }
  return chunks;
}

function normalize(c) {
  let peak = 0;
  for (let i = 0; i < c.length; i++) peak = Math.max(peak, Math.abs(c[i]));
  if (peak < 1e-4) return null;
  const g = 0.9 / Math.max(peak, 0.05); // акырын жазууну күчөтүү
  const out = new Float32Array(c.length);
  for (let i = 0; i < c.length; i++) out[i] = c[i] * g;
  return out;
}

/**
 * Окуу учурундагы таануу. push() — микрофондон келген үлгүлөр (каалаган жыштыкта),
 * finish() — бүт текст. onText(текст) — ар бир бөлүк таанылганда.
 */
export class Session {
  constructor(sampleRate, onText) {
    this.sr = sampleRate;
    this.onText = onText;
    this.buf = [];
    this.bufLen = 0;
    this.texts = [];
    this.queue = Promise.resolve();
    this.pending = 0;
    this.error = null;
    this.closed = false;
  }

  push(samples) {
    if (this.closed) return;
    const x = resample(samples, this.sr);
    this.buf.push(x);
    this.bufLen += x.length;
    if (this.bufLen >= MIN_SEC * SR) this._tryCut(false);
  }

  _take() {
    const all = new Float32Array(this.bufLen);
    let o = 0;
    for (const b of this.buf) {
      all.set(b, o);
      o += b.length;
    }
    return all;
  }

  _tryCut(final) {
    const all = this._take();
    const hop = Math.round(SR * 0.03);
    const rms = frameRms(all, hop);
    const n = rms.length;
    const thr = threshold(rms);
    const minF = Math.floor((MIN_SEC * SR) / hop);
    const maxF = Math.floor((MAX_SEC * SR) / hop);
    // ≥240 мс тыныгуунун ортосу: MIN_SEC'тен кийинкиси жакшы, болбосо 1.5 сек'тен кийинкиси.
    let cut = -1;
    let early = -1;
    let run = 0;
    const lowF = Math.floor((1.5 * SR) / hop);
    for (let i = 0; i < Math.min(n, maxF); i++) {
      if (rms[i] <= thr) {
        run++;
        const mid = i - Math.floor(run / 2);
        if (run >= 8 && mid >= minF) cut = mid;
        else if (run >= 8 && mid >= lowF) early = mid;
      } else run = 0;
    }
    if (cut < 0 && n >= maxF) cut = early;
    if (cut < 0 && n >= maxF * 1.4) {
      // Узак тыныгуусуз окуу: сөздүн ортосунан эмес, эң тынч жерден кесебиз.
      let best = Infinity;
      for (let i = minF; i < maxF - 2; i++) {
        const v = rms[i] + rms[i + 1] + rms[i + 2];
        if (v < best) {
          best = v;
          cut = i + 1;
        }
      }
    }
    if (cut < 0) return;
    const head = all.slice(0, cut * hop);
    const tail = all.slice(cut * hop);
    this.buf = [tail];
    this.bufLen = tail.length;
    this._send(head);
    if (this.bufLen >= MIN_SEC * SR) this._tryCut(final);
  }

  _send(chunk) {
    const hop = Math.round(SR * 0.03);
    const rms = frameRms(chunk, hop);
    let loud = 0;
    for (const v of rms) if (v > 0.002) loud++;
    if (loud < 5) return; // сөз жок
    const x = normalize(chunk);
    if (!x) return;
    const idx = this.texts.length;
    this.texts.push('');
    this.pending++;
    const sec = (x.length / SR).toFixed(1);
    this.queue = this.queue.then(() => call('chunk', x)).then((m) => {
      console.debug(`kyasr chunk ${idx} (${sec}s): ${m.text}`);
      this.texts[idx] = m.text;
      this.pending--;
      this.onText?.(this.text());
    }).catch((e) => {
      this.pending--;
      this.error = String(e.message || e);
    });
  }

  text() {
    return this.texts.filter(Boolean).join(' ');
  }

  /** Калган үндү таанып, бүт текстти кайтарат. */
  async finish() {
    this.closed = true;
    const rest = this._take();
    this.buf = [];
    this.bufLen = 0;
    for (const c of splitAtPauses(rest)) this._send(c);
    await this.queue;
    if (this.error && !this.texts.some(Boolean)) throw new Error(this.error);
    return this.text();
  }

  /** Канча бөлүк али таанылууда. */
  left() {
    return this.pending;
  }
}

export function session(sampleRate, onText) {
  return new Session(sampleRate, onText);
}

/** Даяр жазууну (16 кГц эмес болсо да) таануу: WAV жүктөгөндө. */
export async function transcribe(samples, sampleRate) {
  const s = new Session(sampleRate || SR, null);
  s.closed = false;
  const x = resample(samples, sampleRate || SR);
  s.buf = [x];
  s.bufLen = x.length;
  s.closed = true;
  const rest = s._take();
  s.buf = [];
  s.bufLen = 0;
  for (const c of splitAtPauses(rest)) s._send(c);
  await s.queue;
  if (s.error && !s.texts.some(Boolean)) throw new Error(s.error);
  return s.text();
}
