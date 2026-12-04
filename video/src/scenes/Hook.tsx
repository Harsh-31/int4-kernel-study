// Scene 1: "Every word an AI writes ... matrix multiplication."
import React from "react";
import { AbsoluteFill, random, useCurrentFrame, useVideoConfig } from "remotion";
import { Breathe, Entrance, SceneShell, WordReveal, useSpringAt } from "../components/Motion";
import { Chip } from "../components/Ui";
import { heroGlow, theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const COLS = 24;
const ROWS = 12;

// A field of numbers that ripples in from the centre: the "matrix" backdrop.
const NumberField: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const cw = width / COLS;
  const ch = height / ROWS;
  return (
    <AbsoluteFill>
      {Array.from({ length: COLS * ROWS }).map((_, i) => {
        const c = i % COLS;
        const r = Math.floor(i / COLS);
        const dist = Math.hypot(c - COLS / 2, (r - ROWS / 2) * 1.6);
        const appear = Math.min(1, Math.max(0, (frame - dist * 0.08 * fps) / (0.4 * fps)));
        const twinkle = 0.5 + 0.5 * Math.sin(frame / 9 + random(`t${i}`) * 20);
        const v = (random(`v${i}`) * 2 - 1).toFixed(2);
        return (
          <div key={i} style={{ position: "absolute", left: c * cw, top: r * ch, width: cw, height: ch,
            display: "flex", alignItems: "center", justifyContent: "center",
            fontFamily: theme.fonts.mono, fontSize: 17, color: theme.colors.textDim,
            opacity: appear * (0.07 + 0.13 * twinkle) }}>
            {v}
          </div>
        );
      })}
    </AbsoluteFill>
  );
};

export const Hook: React.FC<SceneProps> = ({ lines, dur }) => {
  const [l0, l1] = lines;
  const mmAt = wordAt(l0, "matrix");
  const hero = useSpringAt(mmAt, "smooth");
  const kernels = ["cuBLAS", "TorchAO", "Marlin", "Triton", "CUDA"];
  const chipsAt = wordAt(l1, "five");
  return (
    <SceneShell dur={dur}>
      <NumberField />
      <AbsoluteFill style={{ alignItems: "center", justifyContent: "center", flexDirection: "column", gap: 34 }}>
        <WordReveal text="Every word an AI writes comes from" delay={l0.from} per={3} gap={16}
          style={{ fontFamily: theme.fonts.display, fontWeight: 500, fontSize: 56, color: theme.colors.textDim,
            letterSpacing: "-0.02em", justifyContent: "center" }} />
        <Breathe amp={3}>
          <div style={{ fontFamily: theme.fonts.display, fontWeight: 700, fontSize: 150, lineHeight: 1.02,
            letterSpacing: "-0.035em", color: theme.colors.primary, textAlign: "center",
            textShadow: heroGlow, opacity: hero,
            transform: `translateY(${(1 - hero) * 50}px) scale(${0.92 + 0.08 * hero})` }}>
            matrix multiplication
          </div>
        </Breathe>
        <div style={{ display: "flex", gap: 22, marginTop: 30 }}>
          {kernels.map((k, i) => (
            <Entrance key={k} delay={chipsAt + i * 5} preset="snappy">
              <Chip style={{ fontFamily: theme.fonts.mono, fontSize: 30, padding: "12px 30px" }}>{k}</Chip>
            </Entrance>
          ))}
        </div>
      </AbsoluteFill>
    </SceneShell>
  );
};
