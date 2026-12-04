// Synthesizes the sound effects as 16-bit mono WAVs (no downloads).
// Approach adapted from github.com/haidrrrry/claude-remotion-skill (MIT).
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SR = 44100;
const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "sfx");
mkdirSync(OUT, { recursive: true });

function wav(samples) {
  const n = samples.length;
  const buf = Buffer.alloc(44 + n * 2);
  buf.write("RIFF", 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write("WAVE", 8);
  buf.write("fmt ", 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(SR, 24); buf.writeUInt32LE(SR * 2, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
  buf.write("data", 36); buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), 44 + i * 2);
  return buf;
}

// Deterministic noise so re-runs give identical files.
let seed = 12345;
const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff) * 2 - 1;

// whoosh: low-passed noise that swells and dies
{
  const N = Math.round(0.45 * SR);
  const out = new Float32Array(N);
  let lp = 0;
  for (let i = 0; i < N; i++) {
    const t = i / N;
    const env = Math.sin(Math.PI * Math.pow(t, 0.6)) ** 2;
    lp += (0.03 + 0.2 * Math.sin(Math.PI * t)) * (rnd() - lp);
    out[i] = lp * env * 0.9;
  }
  writeFileSync(join(OUT, "whoosh.wav"), wav(out));
}

// pad: soft, seamless 32 s loop. Every frequency and LFO completes a whole
// number of cycles in 32 s, so the loop point is inaudible.
{
  const L = 32;
  const N = L * SR;
  const out = new Float32Array(N);
  const cyc = (hz) => Math.round(hz * L) / L; // snap to whole cycles per loop
  const notes = [110, 164.81, 220, 261.63, 329.63].map(cyc); // A minor-ish, gentle
  for (let i = 0; i < N; i++) {
    const t = i / SR;
    let s = 0;
    notes.forEach((f, k) => {
      const lfo = 0.6 + 0.4 * Math.sin((2 * Math.PI * (k + 1) * t) / L);
      s += (Math.sin(2 * Math.PI * f * t) + 0.5 * Math.sin(2 * Math.PI * (f + 1 / L * 8) * t)) * lfo;
    });
    out[i] = (s / notes.length) * 0.35;
  }
  writeFileSync(join(OUT, "pad.wav"), wav(out));
}
console.log("sfx written to", OUT);
