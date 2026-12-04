// Kernel 4: our CUDA kernel — one warp (32 threads) per output column,
// coalesced 16-byte loads, then a warp-shuffle reduction tree.
import React from "react";
import { useCurrentFrame } from "remotion";
import { DiagramTitle, KernelLayout } from "../components/KernelLayout";
import { Entrance, tween } from "../components/Motion";
import { Chip } from "../components/Ui";
import { theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const LANES = 32;
const STEP = 27;
const X0 = 48;
const LANE_Y = 96;
const MEM_Y = 250;
const TREE_Y = 392;
const LEVEL_H = 44;

const Diagram: React.FC<SceneProps> = ({ lines }) => {
  const frame = useCurrentFrame();
  const [l0, l1, l2] = lines;
  const lanesAt = wordAt(l0, "thirty-two");
  const grabAt = wordAt(l1, "grabs");
  const sweepAt = wordAt(l1, "sweep");
  const sumAt = wordAt(l2, "pass");
  const sweep = tween(frame, sweepAt - 2, sweepAt + 12, [0, 1]);
  const centre = (lvl: number, j: number) => X0 + (j * 2 ** lvl + 2 ** lvl / 2) * STEP - 4;

  return (
    <>
      <DiagramTitle delay={10}>One warp = 32 threads → one output column</DiagramTitle>
      {/* Threads */}
      {Array.from({ length: LANES }).map((_, i) => (
        <Entrance key={i} delay={lanesAt + i * 0.7} preset="snappy" rise={16}
          style={{ position: "absolute", left: X0 + i * STEP, top: LANE_Y }}>
          <div style={{ width: STEP - 8, height: 62, borderRadius: 10, background: theme.colors.surfaceHi,
            border: `1px solid ${theme.colors.lineHi}` }} />
        </Entrance>
      ))}
      <div style={{ position: "absolute", left: X0, top: LANE_Y + 70, fontFamily: theme.fonts.mono, fontSize: 18,
        color: theme.colors.textDim, opacity: tween(frame, lanesAt + 10, lanesAt + 25, [0, 1]) }}>
        threads t0 … t31
      </div>
      {/* Each thread reaches down to its own 16-byte chunk */}
      {Array.from({ length: LANES }).map((_, i) => {
        const p = tween(frame, grabAt + i * 0.5, grabAt + i * 0.5 + 8, [0, 1]);
        return (
          <div key={i} style={{ position: "absolute", left: X0 + i * STEP + (STEP - 8) / 2 - 1, top: LANE_Y + 96,
            width: 2, height: (MEM_Y - LANE_Y - 100) * p, background: theme.colors.accent, opacity: 0.7 }} />
        );
      })}
      {/* Memory: 32 neighbouring chunks = one 512-byte read */}
      <Entrance delay={grabAt - 6} style={{ position: "absolute", left: X0, top: MEM_Y }}>
        <div style={{ display: "flex" }}>
          {Array.from({ length: LANES }).map((_, i) => (
            <div key={i} style={{ width: STEP, height: 50, borderTop: `1px solid ${theme.colors.lineHi}`,
              borderBottom: `1px solid ${theme.colors.lineHi}`, borderLeft: `1px solid ${theme.colors.line}`,
              background: sweep > i / LANES ? "rgba(34,211,238,0.45)" : theme.colors.surfaceHi }} />
          ))}
        </div>
        <div style={{ fontFamily: theme.fonts.mono, fontSize: 18, color: theme.colors.textDim, marginTop: 10 }}>
          32 × 16 bytes, side by side = one 512-byte read (32 weights per thread)
        </div>
      </Entrance>
      {/* Warp-shuffle reduction: 32 partial sums -> 1 */}
      {Array.from({ length: 6 }).map((_, lvl) => {
        const count = LANES / 2 ** lvl;
        const at = sumAt + lvl * 5;
        const p = tween(frame, at, at + 8, [0, 1]);
        return Array.from({ length: count }).map((__, j) => (
          <React.Fragment key={`${lvl}-${j}`}>
            {lvl > 0 && [0, 1].map((h) => {
              const x1 = centre(lvl - 1, j * 2 + h);
              const x2 = centre(lvl, j);
              const y1 = TREE_Y + (lvl - 1) * LEVEL_H + 6;
              const len = Math.hypot(x2 - x1, LEVEL_H);
              const ang = Math.atan2(LEVEL_H, x2 - x1);
              return <div key={h} style={{ position: "absolute", left: x1 + 4, top: y1, width: len * p, height: 2,
                background: theme.colors.lineHi, transformOrigin: "0 0", transform: `rotate(${ang}rad)` }} />;
            })}
            <div style={{ position: "absolute", left: centre(lvl, j), top: TREE_Y + lvl * LEVEL_H, width: 12, height: 12,
              borderRadius: 6, background: theme.colors.accent, opacity: p, transform: `scale(${0.4 + 0.6 * p})` }} />
          </React.Fragment>
        ));
      })}
      <div style={{ position: "absolute", left: centre(5, 0) + 6, top: TREE_Y + 5 * LEVEL_H + 28, transform: "translateX(-50%)" }}>
        <Entrance delay={sumAt + 32} preset="bouncy">
          <Chip style={{ fontFamily: theme.fonts.mono, fontSize: 22 }}>one output value</Chip>
        </Entrance>
      </div>
      <Entrance delay={sumAt + 10} style={{ position: "absolute", left: X0, top: TREE_Y + 5 * LEVEL_H + 36 }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 20, color: theme.colors.textDim, width: 300 }}>
          warp shuffle: sums pass register to register
        </div>
      </Entrance>
    </>
  );
};

export const Cuda: React.FC<SceneProps> = (props) => {
  const [l0, l1, l2] = props.lines;
  return (
    <KernelLayout dur={props.dur} index={5} name="CUDA" kind="ours · C++"
      bullets={[
        { text: "We control every thread", at: wordAt(l0, "controls") },
        { text: "Neighbouring threads read neighbouring weights: one clean sweep", at: wordAt(l1, "grabs") },
        { text: "Threads pass partial sums to each other", at: wordAt(l2, "pass") },
      ]}
      latencyUs={71} speedup={2.23} latencyAt={wordAt(l2, "seventy")}
      diagram={<Diagram {...props} />} />
  );
};
