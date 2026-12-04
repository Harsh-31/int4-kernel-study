// Scene 2: how one word is generated.
// tokens -> vector x -> x times W (one output per column) -> scores -> "fast".
import React from "react";
import { random, useCurrentFrame, useVideoConfig } from "remotion";
import { Entrance, SceneShell, tween, useSpringAt } from "../components/Motion";
import { Chip, Eyebrow } from "../components/Ui";
import { heroGlow, theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const K_ROWS = 9; // drawn rows of W (stands for K = 4096)
const N_COLS = 14; // drawn columns of W (stands for N = 28,672)
const CELL = 46;
const STEP = 50;
const MX = 560; // matrix left
const MY = 330; // matrix top

const Token: React.FC<{ text: string; delay: number; hero?: boolean }> = ({ text, delay, hero }) => {
  const p = useSpringAt(delay, hero ? "bouncy" : "snappy");
  return (
    <div style={{ opacity: p, transform: `translateY(${(1 - p) * 30}px) scale(${0.85 + 0.15 * p})`,
      padding: "8px 26px", borderRadius: 16, fontFamily: theme.fonts.display, fontWeight: 600, fontSize: 64,
      color: hero ? theme.colors.primary : theme.colors.text, letterSpacing: "-0.02em",
      border: `1px solid ${hero ? theme.colors.primary : theme.colors.lineHi}`,
      background: hero ? "rgba(139,92,246,0.12)" : theme.colors.surfaceHi,
      boxShadow: hero ? heroGlow : "none" }}>
      {text}
    </div>
  );
};

export const Word: React.FC<SceneProps> = ({ lines, dur }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const [l0, l1, l2, l3] = lines;

  // Matrix sweep: column n lights while output n is computed.
  const sweepFrom = wordAt(l2, "layer");
  const sweepTo = wordAt(l2, "until");
  const col = tween(frame, sweepFrom, sweepTo, [0, N_COLS], theme.ease.inOut);
  const scoresAt = wordAt(l2, "score", 0.85);
  const winAt = wordAt(l3, "fast");
  const win = useSpringAt(winAt, "smooth");
  const blink = Math.sin(frame / (0.25 * fps)) > 0 ? 1 : 0.15;

  const vocab = [
    { w: "fast", p: 0.61 },
    { w: "powerful", p: 0.22 },
    { w: "hot", p: 0.09 },
    { w: "busy", p: 0.05 },
  ];

  return (
    <SceneShell dur={dur}>
      <Eyebrow style={{ position: "absolute", left: theme.size.margin, top: 70 }}>How one word is made</Eyebrow>

      {/* The prompt, with a slot for the next word */}
      <div style={{ position: "absolute", top: 120, left: 0, right: 0, display: "flex", justifyContent: "center", gap: 18 }}>
        {["The", "GPU", "is"].map((t, i) => <Token key={t} text={t} delay={l0.from + 4 + i * 5} />)}
        <div style={{ width: 210, display: "flex", alignItems: "center" }}>
          {frame < winAt ? (
            <div style={{ width: 6, height: 70, marginLeft: 10, background: theme.colors.accent,
              opacity: frame > l0.from + 18 ? blink : 0 }} />
          ) : (
            <Token text="fast" delay={winAt} hero />
          )}
        </div>
      </div>

      {/* Vector x */}
      {Array.from({ length: K_ROWS }).map((_, r) => (
        <Entrance key={`x${r}`} delay={l1.from + 6 + r * 3} preset="snappy"
          style={{ position: "absolute", left: MX - 160, top: MY + r * STEP }}>
          <div style={{ width: 110, height: CELL, borderRadius: 10, border: `1px solid ${theme.colors.accent}`,
            background: theme.colors.accentSoft, display: "flex", alignItems: "center", justifyContent: "center",
            fontFamily: theme.fonts.mono, fontSize: 21, color: theme.colors.text }}>
            {(random(`x${r}`) * 2 - 1).toFixed(2)}
          </div>
        </Entrance>
      ))}
      <Entrance delay={l1.from + 20} style={{ position: "absolute", left: MX - 190, top: MY + K_ROWS * STEP + 14, width: 170, textAlign: "center" }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 22, color: theme.colors.textDim }}>vector</div>
      </Entrance>
      <Entrance delay={l2.from} style={{ position: "absolute", left: MX - 44, top: MY + (K_ROWS * STEP) / 2 - 30 }}>
        <div style={{ fontFamily: theme.fonts.display, fontSize: 44, color: theme.colors.textDim }}>×</div>
      </Entrance>

      {/* Weight matrix W */}
      {Array.from({ length: K_ROWS * N_COLS }).map((_, i) => {
        const r = Math.floor(i / N_COLS);
        const c = i % N_COLS;
        const lit = col > c && col < c + 1.6 && col < N_COLS ? 1 : 0;
        const done = col >= c + 1;
        return (
          <Entrance key={`w${i}`} delay={l2.from + (r + c) * 0.8} preset="snappy" rise={16}
            style={{ position: "absolute", left: MX + c * STEP, top: MY + r * STEP }}>
            <div style={{ width: CELL, height: CELL, borderRadius: 8,
              border: `1px solid ${lit ? theme.colors.accent : theme.colors.line}`,
              background: lit ? "rgba(34,211,238,0.35)" : done ? "rgba(255,255,255,0.06)" : theme.colors.surfaceHi }} />
          </Entrance>
        );
      })}
      <Entrance delay={l2.from + 10} style={{ position: "absolute", left: MX, top: MY - 52 }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 24, color: theme.colors.textDim }}>
          weights <span style={{ fontFamily: theme.fonts.mono, color: theme.colors.text }}>W</span> · one layer is 4096 × 28,672
        </div>
      </Entrance>
      <Entrance delay={wordAt(l2, "layer after")} preset="bouncy" style={{ position: "absolute", left: MX + N_COLS * STEP - 150, top: MY - 62 }}>
        <Chip style={{ fontFamily: theme.fonts.mono, fontSize: 24 }}>× 32 layers</Chip>
      </Entrance>

      {/* Output row: one value per column */}
      {Array.from({ length: N_COLS }).map((_, c) => {
        const p = tween(frame, sweepFrom + ((sweepTo - sweepFrom) * (c + 1)) / N_COLS - 2,
          sweepFrom + ((sweepTo - sweepFrom) * (c + 1)) / N_COLS + 6, [0, 1]);
        return (
          <div key={`y${c}`} style={{ position: "absolute", left: MX + c * STEP, top: MY + K_ROWS * STEP + 18,
            width: CELL, height: CELL, borderRadius: 8, opacity: p, transform: `translateY(${(1 - p) * -18}px)`,
            border: `1px solid ${theme.colors.accent}`, background: theme.colors.accentSoft }} />
        );
      })}

      {/* Vocabulary scores */}
      <div style={{ position: "absolute", left: 1330, top: MY + 20, width: 470 }}>
        <Entrance delay={scoresAt}>
          <div style={{ fontFamily: theme.fonts.body, fontSize: 24, color: theme.colors.textDim, marginBottom: 22 }}>
            score for every word
          </div>
        </Entrance>
        {vocab.map((v, i) => {
          const grow = tween(frame, scoresAt + 4 + i * 4, scoresAt + 26 + i * 4, [0, 1]);
          const isWin = i === 0;
          const dim = isWin ? 1 : 1 - 0.55 * win;
          return (
            <div key={v.w} style={{ display: "flex", alignItems: "center", gap: 18, height: 62, opacity: dim * Math.min(1, grow * 3) }}>
              <div style={{ width: 140, textAlign: "right", fontFamily: theme.fonts.display, fontWeight: 600, fontSize: 32,
                color: theme.colors.text }}>{v.w}</div>
              <div style={{ height: 30, borderRadius: 8, width: 280 * v.p * grow / 0.61,
                background: isWin && win > 0.5 ? theme.colors.accent : "rgba(255,255,255,0.28)" }} />
              <div style={{ fontFamily: theme.fonts.mono, fontSize: 22, color: theme.colors.textDim }}>{v.p.toFixed(2)}</div>
            </div>
          );
        })}
      </div>

      <Entrance delay={wordAt(l3, "then")} preset="snappy" style={{ position: "absolute", left: 1330, top: MY + 360 }}>
        <Chip style={{ fontSize: 24 }}>then repeat for the next word</Chip>
      </Entrance>
    </SceneShell>
  );
};
