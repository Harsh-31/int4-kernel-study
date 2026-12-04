// theme.ts — single source of truth (colors, easings, springs, fonts, layout).
// Never inline a hex color or easing in a component.
import { Easing } from "remotion";
import { body, display, mono } from "./fonts";

export const theme = {
  colors: {
    bg: "#0A0A0F",
    bgAlt: "#12121A",
    surface: "rgba(255,255,255,0.035)",
    surfaceHi: "rgba(255,255,255,0.07)",
    line: "rgba(255,255,255,0.10)",
    lineHi: "rgba(255,255,255,0.22)",
    primary: "#8B5CF6", // THE hero color — at most one element per frame
    accent: "#22D3EE", // data moving through the diagrams
    accentSoft: "rgba(34,211,238,0.18)",
    tints: ["#22D3EE", "#2DD4BF", "#38BDF8", "#94A3B8"], // TorchAO tile groups
    text: "#F4F4F5",
    textDim: "#A1A1AA",
    textFaint: "#52525B",
    glow: "rgba(139,92,246,0.45)",
    shadow: "rgba(0,0,0,0.55)",
  },
  fonts: { display, body, mono },
  // Linear easing is forbidden.
  ease: {
    out: Easing.bezier(0.16, 1, 0.3, 1),
    inOut: Easing.bezier(0.83, 0, 0.17, 1),
    in: Easing.bezier(0.7, 0, 0.84, 0),
  },
  spring: {
    snappy: { damping: 14, stiffness: 160, mass: 0.6 },
    smooth: { damping: 20, stiffness: 90, mass: 1 },
    bouncy: { damping: 11, stiffness: 170, mass: 0.7 },
  },
  // Pacing (seconds) around each voice line.
  pace: { lead: 0.35, gap: 0.3, tail: 0.6 },
  size: { w: 1920, h: 1080, fps: 30, margin: 120 },
} as const;

export const heroGlow = `0 0 50px ${theme.colors.glow}, 0 0 110px rgba(139,92,246,0.2)`;
