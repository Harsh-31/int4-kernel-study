// Reusable motion primitives. Every interpolate is eased and clamped.
import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { theme } from "../theme";

type SpringName = keyof typeof theme.spring;
type EaseFn = (t: number) => number;

/** Spring progress 0..1 starting at `delay` frames. */
export const useSpringAt = (delay: number, preset: SpringName = "smooth") => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return spring({ frame: frame - delay, fps, config: theme.spring[preset] });
};

/** Eased, clamped tween of the current frame between two frames. */
export const tween = (frame: number, from: number, to: number, out: [number, number],
  easing: EaseFn = theme.ease.out) =>
  interpolate(frame, [from, Math.max(to, from + 1)], out,
    { easing, extrapolateLeft: "clamp", extrapolateRight: "clamp" });

/** Fade + rise + scale entrance. */
export const Entrance: React.FC<{ delay?: number; rise?: number; preset?: SpringName;
  style?: React.CSSProperties; children: React.ReactNode }> =
  ({ delay = 0, rise = 36, preset = "smooth", style, children }) => {
    const p = useSpringAt(delay, preset);
    return (
      <div style={{ opacity: p, transform: `translateY(${interpolate(p, [0, 1], [rise, 0])}px) scale(${interpolate(p, [0, 1], [0.94, 1])})`, ...style }}>
        {children}
      </div>
    );
  };

/** Word-by-word reveal (pixel gap, not em). */
export const WordReveal: React.FC<{ text: string; delay?: number; per?: number; gap?: number;
  style?: React.CSSProperties; wordStyle?: (w: string, i: number) => React.CSSProperties }> =
  ({ text, delay = 0, per = 3, gap = 18, style, wordStyle }) => {
    const frame = useCurrentFrame();
    const { fps } = useVideoConfig();
    return (
      <div style={{ display: "flex", flexWrap: "wrap", columnGap: gap, ...style }}>
        {text.split(" ").map((w, i) => {
          const p = spring({ frame: frame - delay - i * per, fps, config: theme.spring.snappy });
          return (
            <span key={i} style={{ display: "inline-block", opacity: p,
              transform: `translateY(${interpolate(p, [0, 1], [34, 0])}px)`, ...(wordStyle?.(w, i) ?? {}) }}>
              {w}
            </span>
          );
        })}
      </div>
    );
  };

/** Scene wrapper: quick entrance and a faster exit (whole scene). */
export const SceneShell: React.FC<{ dur: number; children: React.ReactNode }> = ({ dur, children }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const exitLen = Math.round(0.33 * fps);
  const exitP = tween(frame, dur - exitLen, dur - 1, [0, 1], theme.ease.in);
  return (
    <AbsoluteFill style={{ opacity: 1 - exitP, filter: `blur(${exitP * 6}px)`,
      transform: `translateY(${-40 * exitP}px) scale(${1 - 0.02 * exitP})` }}>
      {children}
    </AbsoluteFill>
  );
};

/** Gentle idle float for anything on screen for more than ~2 s. */
export const Breathe: React.FC<{ seed?: number; amp?: number; children: React.ReactNode;
  style?: React.CSSProperties }> = ({ seed = 0, amp = 4, children, style }) => {
  const frame = useCurrentFrame();
  const y = Math.sin(frame / 30 + seed) * amp;
  const s = 1 + Math.sin(frame / 24 + seed) * 0.006;
  return <div style={{ transform: `translateY(${y}px) scale(${s})`, ...style }}>{children}</div>;
};

/** Number that counts up with a spring; tabular digits avoid jitter. */
export const Counter: React.FC<{ to: number; delay: number; decimals?: number;
  style?: React.CSSProperties }> = ({ to, delay, decimals = 0, style }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  // Settles in ~0.5 s so the final number is on screen while it is spoken.
  const p = spring({ frame: frame - delay, fps, config: { damping: 24, stiffness: 150 } });
  return <span style={{ fontVariantNumeric: "tabular-nums", ...style }}>{(to * p).toFixed(decimals)}</span>;
};
