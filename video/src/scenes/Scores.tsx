// Scene: side-by-side latency. Numbers from the final CARC A100 run
// (results/nvidia-a100-80gb-pcie_2026-11-29T114023+0000.csv), mlp_up, M=1, G=128.
import React from "react";
import { useCurrentFrame } from "remotion";
import { Entrance, SceneShell, tween } from "../components/Motion";
import { Eyebrow } from "../components/Ui";
import { heroGlow, theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const ROWS = [
  { name: "cuBLAS FP16", cue: "cue-blass", us: 157.7, x: 1.0, note: "baseline" },
  { name: "Triton (ours)", cue: "triton", us: 135.7, x: 1.16 },
  { name: "CUDA (ours)", cue: "our cuda", us: 70.7, x: 2.23, hero: true },
  { name: "TorchAO*", cue: "torch a o", us: 57.3, x: 2.75 },
  { name: "Marlin", cue: "marlin", us: 50.2, x: 3.14, note: "fastest tested" },
];
const MAX_W = 860;

export const Scores: React.FC<SceneProps> = ({ lines, dur }) => {
  const frame = useCurrentFrame();
  const [l0] = lines;
  return (
    <SceneShell dur={dur}>
      <Eyebrow style={{ position: "absolute", left: theme.size.margin, top: 70 }}>Side by side</Eyebrow>
      <Entrance delay={2} style={{ position: "absolute", left: theme.size.margin, top: 120 }}>
        <div style={{ fontFamily: theme.fonts.display, fontWeight: 700, fontSize: 72, letterSpacing: "-0.03em", color: theme.colors.text }}>
          Time for one layer, one word <span style={{ color: theme.colors.textDim, fontWeight: 500, fontSize: 40 }}>(lower is faster)</span>
        </div>
      </Entrance>
      <div style={{ position: "absolute", left: theme.size.margin, top: 290, display: "flex", flexDirection: "column", gap: 34 }}>
        {ROWS.map((r) => {
          const at = wordAt(l0, r.cue);
          const grow = tween(frame, at - 3, at + 22, [0, 1]);
          const show = tween(frame, at - 3, at + 8, [0, 1]);
          return (
            <div key={r.name} style={{ display: "flex", alignItems: "center", gap: 28, opacity: show,
              transform: `translateX(${(1 - show) * -30}px)` }}>
              <div style={{ width: 300, textAlign: "right", fontFamily: theme.fonts.display, fontWeight: 600, fontSize: 38,
                color: r.hero ? theme.colors.primary : theme.colors.text }}>{r.name}</div>
              <div style={{ width: (MAX_W * r.us * grow) / ROWS[0].us, height: 58, borderRadius: 12,
                background: r.hero ? theme.colors.primary : r.x === 1 ? "rgba(255,255,255,0.28)" : theme.colors.accent,
                boxShadow: r.hero ? heroGlow : "none", opacity: r.hero ? 1 : 0.85 }} />
              <div style={{ fontFamily: theme.fonts.mono, fontSize: 32, color: theme.colors.text, fontVariantNumeric: "tabular-nums" }}>
                {(r.us * grow).toFixed(1)} µs
              </div>
              <div style={{ fontFamily: theme.fonts.mono, fontSize: 26, color: theme.colors.textDim }}>
                {r.x.toFixed(2)}×{r.note ? ` · ${r.note}` : ""}
              </div>
            </div>
          );
        })}
      </div>
      <Entrance delay={wordAt(l0, "marlin") + 10} style={{ position: "absolute", left: theme.size.margin, top: 790, width: 1680 }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 21, color: theme.colors.textDim, lineHeight: 1.5 }}>
          Llama-3-8B mlp_up layer (4096 → 28,672), batch 1, group size 128, NVIDIA A100-80GB, median of ≥100 runs. Speedup vs cuBLAS FP16.
          <br />*TorchAO timed as the kernel only, without the FP16↔BF16 casts a real FP16 model would pay.
        </div>
      </Entrance>
    </SceneShell>
  );
};
