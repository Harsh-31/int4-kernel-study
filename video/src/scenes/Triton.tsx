// Kernel 3: our Triton kernel — tiles; at batch 1 too few tiles, so split-K.
import React from "react";
import { useCurrentFrame } from "remotion";
import { DiagramTitle, KernelLayout } from "../components/KernelLayout";
import { Entrance, tween, useSpringAt } from "../components/Motion";
import { Chip } from "../components/Ui";
import { theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const K_ROWS = 8;
const N_COLS = 16;
const STEP = 50;
const MX = 80;
const MY = 100;
const BLOCK_N = 4; // columns per program
const SPLIT = 4; // pieces along K after split-K
const SM_COLS = 27;
const SM_ROWS = 4; // 108 SMs on an A100

const Diagram: React.FC<SceneProps> = ({ lines }) => {
  const frame = useCurrentFrame();
  const [l0, l1] = lines;
  const tilesAt = wordAt(l0, "tiles");
  const idleAt = wordAt(l1, "weren't");
  const splitAt = wordAt(l1, "split");
  const split = useSpringAt(splitAt + 4, "smooth");
  const programs = N_COLS / BLOCK_N;
  // Busy SMs: few before split-K, all after (schematic).
  const busy = Math.round(tween(frame, splitAt + 4, splitAt + 34, [programs * 6, SM_COLS * SM_ROWS], theme.ease.inOut));

  return (
    <>
      <DiagramTitle delay={10}>Each program takes one tile: unpack, then tl.dot</DiagramTitle>
      {Array.from({ length: K_ROWS * N_COLS }).map((_, i) => {
        const r = Math.floor(i / N_COLS);
        const c = i % N_COLS;
        return (
          <Entrance key={i} delay={10 + (r + c) * 0.6} preset="snappy" rise={12}
            style={{ position: "absolute", left: MX + c * STEP, top: MY + r * STEP }}>
            <div style={{ width: STEP - 6, height: STEP - 6, borderRadius: 7, background: theme.colors.surfaceHi,
              border: `1px solid ${theme.colors.line}` }} />
          </Entrance>
        );
      })}
      {/* Program tiles: tall blocks, then split along K into pieces */}
      {Array.from({ length: programs }).map((_, b) => (
        <Entrance key={b} delay={tilesAt + b * 5} preset="snappy" rise={0}
          style={{ position: "absolute", left: MX - 4 + b * BLOCK_N * STEP, top: MY - 4 }}>
          <div style={{ width: BLOCK_N * STEP - 2, height: K_ROWS * STEP - 2, borderRadius: 10,
            border: `2px solid ${theme.colors.accent}`, background: "rgba(34,211,238,0.10)" }} />
          {Array.from({ length: SPLIT - 1 }).map((__, s) => (
            <div key={s} style={{ position: "absolute", left: 0, top: ((s + 1) * K_ROWS * STEP) / SPLIT - 2,
              width: (BLOCK_N * STEP - 2) * split, height: 3, background: theme.colors.accent }} />
          ))}
        </Entrance>
      ))}
      <div style={{ position: "absolute", left: MX, top: MY + K_ROWS * STEP + 10, fontFamily: theme.fonts.mono,
        fontSize: 20, color: theme.colors.textDim, opacity: tween(frame, tilesAt, tilesAt + 15, [0, 1]) }}>
        {split < 0.5 ? `${programs} programs` : `${programs * SPLIT} programs (split-K)`}
      </div>

      {/* The GPU's 108 SMs */}
      <Entrance delay={idleAt - 6} style={{ position: "absolute", left: MX, top: 560 }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 22, color: theme.colors.textDim, marginBottom: 12 }}>
          GPU cores (108 SMs): <span style={{ color: theme.colors.text }}>{split < 0.5 ? "mostly idle" : "all busy"}</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${SM_COLS}, 24px)`, gap: 6 }}>
          {Array.from({ length: SM_COLS * SM_ROWS }).map((_, i) => (
            <div key={i} style={{ width: 24, height: 18, borderRadius: 4,
              background: i < busy ? theme.colors.accent : theme.colors.surfaceHi,
              border: `1px solid ${theme.colors.line}` }} />
          ))}
        </div>
      </Entrance>
      <Entrance delay={splitAt} preset="bouncy" style={{ position: "absolute", right: 40, top: MY + K_ROWS * STEP + 2 }}>
        <Chip style={{ fontFamily: theme.fonts.mono, fontSize: 22 }}>split-K: cut the long dimension</Chip>
      </Entrance>
    </>
  );
};

export const Triton: React.FC<SceneProps> = (props) => {
  const [l0, l1, l2] = props.lines;
  return (
    <KernelLayout dur={props.dur} index={4} name="Triton" kind="ours · Python"
      bullets={[
        { text: "Written in Python, thinking in tiles", at: wordAt(l0, "python") },
        { text: "Batch 1: too few tiles, so most of the GPU sits idle", at: wordAt(l1, "weren't") },
        { text: "Split-K: split the long dimension too", at: wordAt(l1, "split") },
      ]}
      latencyUs={136} speedup={1.16} latencyAt={l2.from}
      diagram={<Diagram {...props} />} />
  );
};
