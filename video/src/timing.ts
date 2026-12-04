// Turns the voice timing file into frame numbers, so every scene is exactly as
// long as its narration (plus small pauses).
import data from "./voice-timings.json";
import { theme } from "./theme";

const { fps } = theme.size;
const sec = (s: number) => Math.round(s * fps);

export type Line = { from: number; dur: number; cap: string; say: string; file: string };
export type SceneTiming = { id: string; from: number; dur: number; lines: Line[] };
export type SceneProps = { lines: Line[]; dur: number };

export const scenes: SceneTiming[] = (() => {
  let t = 0;
  return data.scenes.map((s) => {
    let local = sec(theme.pace.lead);
    const lines: Line[] = s.lines.map((l: { file: string; sec: number; cap: string; say?: string }) => {
      const d = Math.ceil(l.sec * fps);
      const line = { from: local, dur: d, cap: l.cap, say: l.say ?? l.cap, file: l.file };
      local += d + sec(theme.pace.gap);
      return line;
    });
    const dur = local - sec(theme.pace.gap) + sec(theme.pace.tail);
    const scene = { id: s.id, from: t, dur, lines };
    t += dur;
    return scene;
  });
})();

export const TOTAL_FRAMES = scenes.reduce((a, s) => a + s.dur, 0);

/** Frame (scene-relative) at which `word` is spoken in a line, estimated from
 *  its character position. Good to within a few frames for neural TTS. */
export const wordAt = (line: Line, word: string, fallback = 0): number => {
  const i = line.say.toLowerCase().indexOf(word.toLowerCase());
  const frac = i < 0 ? fallback : i / line.say.length;
  return Math.round(line.from + frac * line.dur);
};
