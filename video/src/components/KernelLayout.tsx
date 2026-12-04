// Shared layout for the four kernel scenes:
// left = name, what it does, latency; right = animated diagram card.
import React from "react";
import { Breathe, Counter, Entrance, SceneShell, useSpringAt } from "./Motion";
import { Card, Eyebrow } from "./Ui";
import { heroGlow, theme } from "../theme";

export const CARD = { x: 840, y: 150, w: 960, h: 720 };
export const KERNEL_COUNT = 5;

export type Bullet = { text: string; at: number };

export const KernelLayout: React.FC<{
  dur: number;
  index: number;
  name: string;
  kind: string;
  bullets: Bullet[];
  latencyUs: number;
  speedup: number;
  latencyAt: number;
  footnote?: string;
  diagram: React.ReactNode;
}> = ({ dur, index, name, kind, bullets, latencyUs, speedup, latencyAt, footnote, diagram }) => {
  const lat = useSpringAt(latencyAt, "bouncy");
  const left = theme.size.margin;
  return (
    <SceneShell dur={dur}>
      <div style={{ position: "absolute", left, top: 150, width: 640 }}>
        <Entrance delay={0}>
          <Eyebrow>Kernel {index} of {KERNEL_COUNT} · {kind}</Eyebrow>
        </Entrance>
        <Entrance delay={4}>
          <div style={{ fontFamily: theme.fonts.display, fontWeight: 700, fontSize: 116, lineHeight: 1.05,
            letterSpacing: "-0.035em", color: theme.colors.text, marginTop: 14 }}>{name}</div>
        </Entrance>
        <div style={{ marginTop: 30, display: "flex", flexDirection: "column", gap: 18 }}>
          {bullets.map((b, i) => (
            <Entrance key={i} delay={b.at} rise={24}>
              <div style={{ display: "flex", gap: 16, fontFamily: theme.fonts.body, fontSize: 30, lineHeight: 1.3,
                color: theme.colors.textDim }}>
                <div style={{ width: 8, height: 8, borderRadius: 4, background: theme.colors.accent, marginTop: 16, flexShrink: 0 }} />
                <div>{b.text}</div>
              </div>
            </Entrance>
          ))}
        </div>
      </div>

      {/* Latency: the one hero element in these scenes */}
      <div style={{ position: "absolute", left, top: 690, opacity: lat,
        transform: `translateY(${(1 - lat) * 30}px)` }}>
        <Breathe amp={2}>
          <div style={{ display: "flex", alignItems: "baseline", gap: 14 }}>
            <Counter to={latencyUs} delay={latencyAt} style={{ fontFamily: theme.fonts.display, fontWeight: 700,
              fontSize: 120, color: theme.colors.primary, textShadow: heroGlow, letterSpacing: "-0.03em" }} />
            <span style={{ fontFamily: theme.fonts.display, fontSize: 44, color: theme.colors.textDim }}>µs</span>
            <span style={{ marginLeft: 24, fontFamily: theme.fonts.mono, fontSize: 30, color: theme.colors.text }}>
              {speedup.toFixed(2)}× <span style={{ color: theme.colors.textDim }}>vs cuBLAS</span>
            </span>
          </div>
        </Breathe>
        <div style={{ fontFamily: theme.fonts.mono, fontSize: 19, color: theme.colors.textFaint, marginTop: 4 }}>
          Llama-3-8B mlp_up · 4096 → 28,672 · batch 1 · A100
        </div>
      </div>

      <Entrance delay={6} rise={40} style={{ position: "absolute", left: CARD.x, top: CARD.y }}>
        <Card style={{ position: "relative", width: CARD.w, height: CARD.h }}>{diagram}</Card>
      </Entrance>
      {footnote && (
        <Entrance delay={latencyAt} style={{ position: "absolute", left: CARD.x, top: CARD.y + CARD.h + 14, width: CARD.w }}>
          <div style={{ fontFamily: theme.fonts.body, fontSize: 20, color: theme.colors.textDim }}>{footnote}</div>
        </Entrance>
      )}
    </SceneShell>
  );
};

/** Title text at the top of a diagram card. */
export const DiagramTitle: React.FC<{ children: React.ReactNode; delay: number }> = ({ children, delay }) => (
  <Entrance delay={delay} style={{ position: "absolute", left: 40, top: 30 }}>
    <div style={{ fontFamily: theme.fonts.body, fontWeight: 500, fontSize: 26, color: theme.colors.text }}>{children}</div>
  </Entrance>
);
