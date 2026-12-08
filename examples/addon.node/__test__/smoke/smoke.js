// Smoke test for the whisper.cpp node addon: one test per process.
// usage: node smoke.js <addon.node> <outDir> <test> [gpu]
const fs = require('fs');
const path = require('path');
const { promisify } = require('util');

const [, , addonPath, outDir, testName, gpuArg] = process.argv;
const useGpu = gpuArg === 'gpu';
const MODELS = path.join(process.env.APPDATA, 'scribis', '_models');
const W = (f) => path.join(MODELS, 'whisper', f);
const JFK = path.resolve(__dirname, '../../../../samples/jfk.wav');
const JFK_TEXT = 'And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.';

fs.mkdirSync(outDir, { recursive: true });
const addon = require(addonPath);

function readWav(file) {
  const b = fs.readFileSync(file);
  let off = 12, fmt = null, data = null;
  while (off + 8 <= b.length) {
    const id = b.toString('ascii', off, off + 4);
    const size = b.readUInt32LE(off + 4);
    if (id === 'fmt ') {
      fmt = { format: b.readUInt16LE(off + 8), channels: b.readUInt16LE(off + 10), rate: b.readUInt32LE(off + 12), bits: b.readUInt16LE(off + 22) };
    } else if (id === 'data') {
      data = b.subarray(off + 8, Math.min(b.length, off + 8 + size));
    }
    off += 8 + size + (size & 1);
  }
  if (!fmt || !data) throw new Error('bad wav ' + file);
  const bytes = fmt.bits / 8;
  const frames = Math.floor(data.length / (bytes * fmt.channels));
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let s = 0;
    for (let c = 0; c < fmt.channels; c++) {
      const p = (i * fmt.channels + c) * bytes;
      if (fmt.format === 3) s += data.readFloatLE(p);
      else if (fmt.bits === 16) s += data.readInt16LE(p) / 32768;
      else if (fmt.bits === 24) s += data.readIntLE(p, 3) / 8388608;
      else if (fmt.bits === 32) s += data.readInt32LE(p) / 2147483648;
    }
    mono[i] = s / fmt.channels;
  }
  return { rate: fmt.rate, channels: fmt.channels, bits: fmt.bits, pcm: mono, seconds: frames / fmt.rate };
}

function resample(pcm, from, to) {
  if (from === to) return pcm;
  const n = Math.floor((pcm.length * to) / from);
  const out = new Float32Array(n);
  // crude low-pass by averaging when downsampling, linear interpolation otherwise
  const ratio = from / to;
  for (let i = 0; i < n; i++) {
    const x = i * ratio;
    if (ratio > 1) {
      const a = Math.floor(x), b = Math.min(pcm.length, Math.ceil(x + ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += pcm[j];
      out[i] = s / Math.max(1, b - a);
    } else {
      const a = Math.floor(x), f = x - a;
      out[i] = pcm[a] * (1 - f) + (pcm[Math.min(pcm.length - 1, a + 1)] || 0) * f;
    }
  }
  return out;
}

function writeWav16(file, pcm, rate, channels) {
  const n = pcm.length;
  const b = Buffer.alloc(44 + n * 2 * channels);
  b.write('RIFF', 0); b.writeUInt32LE(36 + n * 2 * channels, 4); b.write('WAVEfmt ', 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(channels, 22);
  b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2 * channels, 28); b.writeUInt16LE(2 * channels, 32); b.writeUInt16LE(16, 34);
  b.write('data', 36); b.writeUInt32LE(n * 2 * channels, 40);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-1, Math.min(1, pcm[i])) * 32767;
    for (let c = 0; c < channels; c++) b.writeInt16LE(v | 0, 44 + (i * channels + c) * 2);
  }
  fs.writeFileSync(file, b);
}

function stats(pcm) {
  let peak = 0, sq = 0, nan = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) { nan++; continue; }
    peak = Math.max(peak, Math.abs(v)); sq += v * v;
  }
  return { peak: +peak.toFixed(4), rms: +Math.sqrt(sq / Math.max(1, pcm.length)).toFixed(4), nan };
}

const strip = (o) => {
  if (!o || typeof o !== 'object') return o;
  const r = {};
  for (const k of Object.keys(o)) {
    const v = o[k];
    if (v && (v.buffer instanceof ArrayBuffer || Buffer.isBuffer(v))) r[k] = `<${v.constructor.name} ${v.length}>`;
    else r[k] = v;
  }
  return r;
};

async function tts(name, options, lang) {
  if (options.voice24k) {
    // qwen3-tts requires a 24 kHz reference clip
    const w = readWav(JFK);
    const v = path.join(outDir, 'jfk24k.wav');
    writeWav16(v, resample(w.pcm, w.rate, 24000), 24000, 1);
    options = { ...options, voice: v };
    delete options.voice24k;
  }
  const out = path.join(outDir, name + '.wav');
  if (fs.existsSync(out)) fs.unlinkSync(out);
  const maxFrames = Math.max(120, Math.min(600, options.text.length * 20 + 80));
  process.env.CRISPASR_QWEN3_TTS_MAX_FRAMES = String(maxFrames);
  const res = await promisify(addon.tts)({
    language: lang, speed: 1.0, output_path: out, enable_watermark: false, n_threads: 4,
    use_gpu: useGpu, temperature: 0.9, seed: 42, reuse_instance: false, ...options,
  });
  const wav = readWav(out);
  const info = { result: strip(res), wav: { rate: wav.rate, channels: wav.channels, seconds: +wav.seconds.toFixed(2), ...stats(wav.pcm) } };
  // round-trip: transcribe the synthesized speech with SenseVoice
  const pcm16 = resample(wav.pcm, wav.rate, 16000);
  const back = await promisify(addon.senseVoice)({ model: W('ggml-sense-voice-small-q8_0.bin'), pcmf32: pcm16, language: 'auto', use_gpu: false, use_itn: true, n_threads: 4 });
  info.heard = back.text;
  return info;
}

const tests = {
  async whisper() {
    const r = await promisify(addon.whisper)({ model: W('ggml-large-v2.bin'), language: 'en', fname_inp: JFK, use_gpu: useGpu, flash_attn: true, no_prints: true, no_timestamps: false, audio_ctx: 0, max_len: 0, output_tokens: true });
    return { language: r.language, segments: r.segments.map((s) => [s.start, s.end, s.text]), nTokens: (r.segments[0].tokens || []).length };
  },
  async sensevoice() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.senseVoice)({ model: W('ggml-sense-voice-small-q8_0.bin'), pcmf32: pcm, language: 'auto', use_gpu: useGpu, use_itn: true, n_threads: 4 });
    return { text: r.text, language: r.language, nSegments: r.segments.length };
  },
  async qwenasr() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.qwenASR)({ model: W('qwen3-asr-0.6b.gguf'), aligner_model: W('qwen3-asr-aligner-0.6b.gguf'), pcmf32: pcm, language: 'en', hotwords: [], use_gpu: useGpu, n_threads: 4 });
    const words = (r.segments[0] && r.segments[0].words) || [];
    return { text: r.text, timing: r.timing, nSegments: r.segments.length, nWords: words.length, firstWords: words.slice(0, 4), lastWord: words[words.length - 1] };
  },
  async qwenalign() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.qwenASRAlign)({ model: W('qwen3-asr-aligner-0.6b.gguf'), text: JFK_TEXT, pcmf32: pcm, language: 'en', use_gpu: useGpu });
    return { nWords: r.words.length, first: r.words.slice(0, 3), last: r.words[r.words.length - 1] };
  },
  async parakeet() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.transcribe)({ backend: 'parakeet', model: W('parakeet-tdt-0.6b-v3-q8_0.gguf'), pcmf32: pcm, language: 'en', use_gpu: useGpu, n_threads: 4, aligner_model: '' });
    const words = (r.segments[0] && r.segments[0].words) || [];
    return { text: r.text, backend: r.backend, nSegments: r.segments.length, nWords: words.length, lastWord: words[words.length - 1] };
  },
  async paraformer() {
    // Chinese speech comes from the voxcpm2 / qwen3-tts outputs when present.
    const cands = ['voxcpm2_zh.wav', 'qwen3tts_design_zh.wav', 'qwen3tts_base_zh.wav'].map((f) => path.join(outDir, f)).filter((f) => fs.existsSync(f));
    const src = cands[0] || JFK;
    const w = readWav(src);
    const pcm = resample(w.pcm, w.rate, 16000);
    const r = await promisify(addon.transcribe)({ backend: 'paraformer', model: W('paraformer-zh.gguf'), pcmf32: pcm, language: 'zh', use_gpu: useGpu, n_threads: 4, aligner_model: '' });
    return { source: path.basename(src), text: r.text, backend: r.backend, nSegments: r.segments.length };
  },
  // Cohere Transcribe 2 family: the app passes backend 'cohere'; the addon resolves v2 from the GGUF.
  async cohere2nano_en() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.transcribe)({ backend: 'cohere', model: W('cohere-transcribe-2-nano-q8_0.gguf'), pcmf32: pcm, language: 'en', use_gpu: useGpu, n_threads: 4, aligner_model: '' });
    const words = (r.segments[0] && r.segments[0].words) || [];
    return { text: r.text, backend: r.backend, nSegments: r.segments.length, nWords: words.length, firstWord: words[0], lastWord: words[words.length - 1] };
  },
  async cohere2nano_zh() {
    const cands = ['voxcpm2_zh.wav', 'qwen3tts_design_zh.wav'].map((f) => path.join(outDir, f)).filter((f) => fs.existsSync(f));
    if (!cands.length) throw new Error('run voxcpm2_zh first');
    const w = readWav(cands[0]);
    const r = await promisify(addon.transcribe)({ backend: 'cohere', model: W('cohere-transcribe-2-nano-q8_0.gguf'), pcmf32: resample(w.pcm, w.rate, 16000), language: 'zh', use_gpu: useGpu, n_threads: 4, aligner_model: '' });
    return { source: path.basename(cands[0]), text: r.text, backend: r.backend, nSegments: r.segments.length };
  },
  async cohere2_en() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.transcribe)({ backend: 'cohere', model: W('cohere-transcribe-2-q8_0.gguf'), pcmf32: pcm, language: 'en', use_gpu: useGpu, n_threads: 4, aligner_model: '' });
    const words = (r.segments[0] && r.segments[0].words) || [];
    return { text: r.text, backend: r.backend, nSegments: r.segments.length, nWords: words.length, firstWord: words[0], lastWord: words[words.length - 1] };
  },
  async cohere2_zh() {
    const cands = ['voxcpm2_zh.wav', 'qwen3tts_design_zh.wav'].map((f) => path.join(outDir, f)).filter((f) => fs.existsSync(f));
    if (!cands.length) throw new Error('run voxcpm2_zh first');
    const w = readWav(cands[0]);
    const r = await promisify(addon.transcribe)({ backend: 'cohere', model: W('cohere-transcribe-2-q8_0.gguf'), pcmf32: resample(w.pcm, w.rate, 16000), language: 'zh', use_gpu: useGpu, n_threads: 4, aligner_model: '' });
    return { source: path.basename(cands[0]), text: r.text, backend: r.backend, nSegments: r.segments.length };
  },
  async htdemucs() {
    const w = readWav(JFK);
    const in44 = path.join(outDir, 'jfk44k.wav');
    writeWav16(in44, resample(w.pcm, w.rate, 44100), 44100, 2);
    const stemDir = path.join(outDir, 'stems');
    fs.mkdirSync(stemDir, { recursive: true });
    const r = await promisify(addon.crispasrSeparate)({ model: W('htdemucs-f16.gguf'), file: in44, output_dir: stemDir, stems: 'vocals,no_vocals', n_threads: 4, use_gpu: useGpu, save_files: true, separate: true });
    const out = { status: r.status, sample_rate: r.sample_rate, channels: r.channels, samples: r.samples };
    for (const k of ['vocals_path', 'no_vocals_path']) {
      if (r[k] && fs.existsSync(r[k])) { const s = readWav(r[k]); out[k] = { seconds: +s.seconds.toFixed(2), ...stats(s.pcm) }; } else out[k] = 'MISSING';
    }
    return out;
  },
  async nec() {
    const { pcm } = readWav(JFK);
    const nec = new addon.NEC(W('ggml-nec-model.bin'), { use_gpu: useGpu, ss_model: W('ggml-ss-model.bin') });
    const transcript = 'And so my fellow Americans, ask not what your country can do for you.';
    const r = await new Promise((res, rej) => nec.correct(pcm, transcript, ['Americans', 'country', 'Kennedy'], { n_threads: 4, max_tokens: 128, similarity_threshold: 0.6, debug: false }, (e, v) => (e ? rej(e) : res(v))));
    nec.free();
    return r;
  },
  async ssembed() {
    const { pcm } = readWav(JFK);
    const r = await promisify(addon.extractSSEmbedding)({ model: W('ggml-ss-model.bin'), base_model: W('ggml-nec-model.bin'), pcmf32: pcm, use_gpu: useGpu });
    const e = r.segments[0] && r.segments[0].embedding;
    return { nSegments: r.segments.length, dim: e ? e.length : 0, embStats: e ? stats(e) : null, head: e ? Array.from(e.slice(0, 5)).map((v) => +v.toFixed(4)) : null };
  },
  qwen3tts_base_en: () => tts('qwen3tts_base_en', { model: path.join(MODELS, 'qwen3-tts', 'qwen3-tts-12hz-0.6b-base-q8_0.gguf'), codec_model: path.join(MODELS, 'qwen3-tts', 'qwen3-tts-tokenizer-12hz.gguf'), text: 'The weather is lovely today, so let us take a walk in the park.', voice24k: true, ref_text: JFK_TEXT }, 'en'),
  qwen3tts_base_zh: () => tts('qwen3tts_base_zh', { model: path.join(MODELS, 'qwen3-tts', 'qwen3-tts-12hz-0.6b-base-q8_0.gguf'), codec_model: path.join(MODELS, 'qwen3-tts', 'qwen3-tts-tokenizer-12hz.gguf'), text: '今天天气很好，我们一起去公园散步吧。', voice24k: true, ref_text: JFK_TEXT }, 'zh'),
  qwen3tts_design_zh: () => tts('qwen3tts_design_zh', { model: path.join(MODELS, 'qwen3-tts', 'qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf'), codec_model: path.join(MODELS, 'qwen3-tts', 'qwen3-tts-tokenizer-12hz.gguf'), text: '今天天气很好，我们一起去公园散步吧。', voice: '', ref_text: '', instruct: 'A gentle and warm female voice speaking clearly with a friendly tone.' }, 'zh'),
  voxcpm2_zh: () => tts('voxcpm2_zh', { model: path.join(MODELS, 'voxcpm2', 'voxcpm2-q8_0.gguf'), backend: 'voxcpm2-tts', text: '今天天气很好，我们一起去公园散步吧。', voice: '', instruct: '' }, 'zh'),
  voxcpm2_clone_en: () => tts('voxcpm2_clone_en', { model: path.join(MODELS, 'voxcpm2', 'voxcpm2-q8_0.gguf'), backend: 'voxcpm2-tts', text: 'The weather is lovely today, so let us take a walk in the park.', voice: JFK, instruct: '' }, 'en'),
};

(async () => {
  const t0 = Date.now();
  try {
    const r = await tests[testName]();
    console.log('RESULT ' + JSON.stringify({ test: testName, ok: true, sec: +((Date.now() - t0) / 1000).toFixed(1), peakRssMB: Math.round(process.resourceUsage().maxRSS / 1024), ...r }));
    process.exit(0);
  } catch (e) {
    console.log('RESULT ' + JSON.stringify({ test: testName, ok: false, sec: +((Date.now() - t0) / 1000).toFixed(1), error: String((e && e.message) || e) }));
    process.exit(1);
  }
})();
