// Kernel 3: Marlin (vLLM) — FP16 x INT4 on tensor cores. Weights are repacked
// once into tensor-core tiles; at run time it loads the NEXT tiles from memory
// while the tensor cores work on the current one (a multi-stage pipeline), so
// memory stays busy. Result: fastest at batch 1, and still fast at batch 16.
// Numbers: final CARC A100 run, mlp_up, group size 128.
import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { DiagramTitle, KernelLayout } from "../components/KernelLayout";
import { Entrance, tween } from "../components/Motion";
import { theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const STAGES = ["load from memory", "unpack", "tensor cores"];
const ROW_Y = 104;
const ROW_H = 58;
const ROW_STEP = 74;
const LANE_X = 250; // timeline starts here (inside the card)
const LANE_W = 670;
const SLOT = 150; // one pipeline step, in px

const Pipeline: React.FC<{ start: number }> = ({ start }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  // The timeline scrolls left: tile k sits in stage s during slot k + s, so at
  // any moment all three stages are working on different tiles.
  const shift = Math.max(0, frame - start) * (SLOT / (0.9 * fps));
  const first = Math.floor(shift / SLOT) - 3;
  return (
    <>
      {STAGES.map((name, s) => (
        <Entrance key={name} delay={start - 10 + s * 4} style={{ position: "absolute", left: 40, top: ROW_Y + s * ROW_STEP }}>
          <div style={{ width: 190, height: ROW_H, display: "flex", alignItems: "center", fontFamily: theme.fonts.body,
            fontSize: 22, color: theme.colors.textDim }}>{name}</div>
        </Entrance>
      ))}
      <div style={{ position: "absolute", left: LANE_X, top: ROW_Y, width: LANE_W, height: ROW_STEP * 3,
        overflow: "hidden", opacity: tween(frame, start - 6, start + 8, [0, 1]),
        maskImage: "linear-gradient(90deg, transparent, black 8%, black 92%, transparent)" }}>
        {Array.from({ length: 10 }).map((_, i) => {
          const k = first + i;
          return STAGES.map((_, s) => {
            const x = (k + s) * SLOT - shift + 40;
            if (x < -SLOT || x > LANE_W) return null;
            return (
              <div key={`${k}-${s}`} style={{ position: "absolute", left: x, top: s * ROW_STEP, width: SLOT - 10, height: ROW_H,
                borderRadius: 10, border: `1px solid ${theme.colors.tints[((k % 4) + 4) % 4]}`,
                background: `${theme.colors.tints[((k % 4) + 4) % 4]}40`, display: "flex", alignItems: "center",
                justifyContent: "center", fontFamily: theme.fonts.mono, fontSize: 20, color: theme.colors.text }}>
                tile {k + 4 /* first >= -3, so labels start at 1 and keep counting */}
              </div>
            );
          });
        })}
      </div>
    </>
  );
};

const BATCH = [
  { name: "Marlin", b1: 50.2, b16: 53.2, color: "accent" as const },
  { name: "TorchAO*", b1: 57.3, b16: 217.1, color: "grey" as const },
];
const MAX_US = 217.1;
const BAR_W = 480;

const Diagram: React.FC<SceneProps> = ({ lines }) => {
  const frame = useCurrentFrame();
  const [l0, l1] = lines;
  const pipeAt = wordAt(l0, "loads");
  const batchAt = wordAt(l1, "sixteen");
  return (
    <>
      <DiagramTitle delay={10}>Fetch the next tile while computing this one</DiagramTitle>
      <Pipeline start={pipeAt} />
      <Entrance delay={wordAt(l0, "memory never")} style={{ position: "absolute", left: LANE_X, top: ROW_Y + ROW_STEP * 3 + 6 }}>
        <div style={{ fontFamily: theme.fonts.mono, fontSize: 19, color: theme.colors.textDim }}>
          all three stages busy at once → memory never waits
        </div>
      </Entrance>

      {/* Batch scaling: the thing that sets Marlin apart */}
      <Entrance delay={batchAt - 6} style={{ position: "absolute", left: 40, top: 440, width: 880 }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 24, color: theme.colors.text, marginBottom: 18 }}>
          Time for 1 request vs 16 at once
        </div>
        {BATCH.map((r, i) => (
          <div key={r.name} style={{ display: "flex", flexDirection: "column", gap: 6, marginBottom: 16 }}>
            {[{ label: "1", us: r.b1 }, { label: "16", us: r.b16 }].map((b, j) => {
              const at = batchAt + i * 6 + j * 4;
              const grow = tween(frame, at, at + 20, [0, 1]);
              return (
                <div key={b.label} style={{ display: "flex", alignItems: "center", gap: 14 }}>
                  <div style={{ width: 120, textAlign: "right", fontFamily: theme.fonts.display, fontWeight: 600, fontSize: 22,
                    color: j === 0 ? theme.colors.text : "transparent" }}>{r.name}</div>
                  <div style={{ width: 46, fontFamily: theme.fonts.mono, fontSize: 18, color: theme.colors.textDim }}>×{b.label}</div>
                  <div style={{ height: 22, borderRadius: 6, width: (BAR_W * b.us * grow) / MAX_US,
                    background: r.color === "accent" ? theme.colors.accent : "rgba(255,255,255,0.3)" }} />
                  <div style={{ fontFamily: theme.fonts.mono, fontSize: 20, color: theme.colors.text, opacity: grow,
                    fontVariantNumeric: "tabular-nums" }}>{(b.us * grow).toFixed(0)} µs</div>
                </div>
              );
            })}
          </div>
        ))}
      </Entrance>
    </>
  );
};

export const Marlin: React.FC<SceneProps> = (props) => {
  const [l0, l1] = props.lines;
  return (
    <KernelLayout dur={props.dur} index={3} name="Marlin" kind="vLLM · INT4 · FP16"
      bullets={[
        { text: "The INT4 kernel inside vLLM, on FP16 tensor cores", at: wordAt(l0, "kernel inside") },
        { text: "Loads the next tiles while the current one is computed", at: wordAt(l0, "loads") },
        { text: "Stays fast with many requests at once", at: wordAt(l1, "sixteen") },
      ]}
      latencyUs={50} speedup={3.14} latencyAt={l1.from}
      footnote="*TorchAO timed as the kernel only (no FP16↔BF16 casts). mlp_up layer, group size 128, A100."
      diagram={<Diagram {...props} />} />
  );
};
