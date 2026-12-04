// Kernel 2: TorchAO (tinygemm) — reorders packed 4-bit weights once, ahead of
// time, into the order tensor cores consume; unpacks in registers; BF16 math.
import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { DiagramTitle, KernelLayout } from "../components/KernelLayout";
import { Entrance, tween, useSpringAt } from "../components/Motion";
import { Box } from "../components/Ui";
import { theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const COLS = 8;
const ROWS = 4;
const SX = 104; // cell step x
const SY = 66; // cell step y

const Diagram: React.FC<SceneProps> = ({ lines }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const [l0, l1] = lines;
  const reorderAt = wordAt(l0, "reorders");
  const move = useSpringAt(reorderAt + 6, "smooth");
  const flowAt = l1.from;

  // Each cell belongs to one tensor-core tile (group). In the original order the
  // groups are interleaved; after reordering each group is contiguous.
  const seen = [0, 0, 0, 0];
  const cells = Array.from({ length: ROWS * COLS }).map((_, i) => {
    const r = Math.floor(i / COLS);
    const c = i % COLS;
    const g = (r + Math.floor(c / 2)) % 4;
    const k = seen[g]++;
    return { r, c, g, tr: g, tc: k };
  });

  // A tile travelling through the 3-stage pipeline, looping.
  const period = 1.4 * fps;
  const t = frame > flowAt ? ((frame - flowAt) % period) / period : -1;
  const stage = t < 0 ? -1 : Math.min(2, Math.floor(t * 3));

  return (
    <>
      <DiagramTitle delay={10}>Once, before running: reorder the packed weights</DiagramTitle>
      {cells.map((cell, i) => {
        const x = 64 + (cell.c + (cell.tc - cell.c) * move) * SX;
        const y = 110 + (cell.r + (cell.tr - cell.r) * move) * SY;
        return (
          <Entrance key={i} delay={12 + i * 0.8} preset="snappy" rise={14}
            style={{ position: "absolute", left: x, top: y }}>
            <div style={{ width: 92, height: 54, borderRadius: 8, border: `1px solid ${theme.colors.tints[cell.g]}`,
              background: `${theme.colors.tints[cell.g]}33`, display: "flex", alignItems: "center",
              justifyContent: "center", fontFamily: theme.fonts.mono, fontSize: 18, color: theme.colors.text }}>
              4b
            </div>
          </Entrance>
        );
      })}
      <div style={{ position: "absolute", left: 64, top: 384, fontFamily: theme.fonts.mono, fontSize: 20,
        color: theme.colors.textDim, opacity: tween(frame, 12, 30, [0, 1]) }}>
        {move < 0.5 ? "original order (tiles mixed together)" : "tensor-core order (each tile in one piece)"}
      </div>

      {[
        { label: "4-bit tile", sub: "from memory", x: 56 },
        { label: "Unpack", sub: "in registers", x: 356 },
        { label: "Tensor cores", sub: "BF16 math", x: 656 },
      ].map((b, i) => (
        <Entrance key={b.label} delay={flowAt - 6 + i * 5} preset="snappy">
          <Box label={b.label} sub={b.sub} active={stage === i ? 1 : 0}
            style={{ left: b.x, top: 470, width: 248, height: 130 }} />
          {i < 2 && (
            <div style={{ position: "absolute", left: b.x + 252, top: 518, width: 48, textAlign: "center",
              fontFamily: theme.fonts.display, fontSize: 30, color: theme.colors.textDim }}>→</div>
          )}
        </Entrance>
      ))}
      {t >= 0 && (
        <div style={{ position: "absolute", left: 80 + t * 780, top: 630, width: 28, height: 28, borderRadius: 14,
          background: theme.colors.accent, boxShadow: `0 0 24px ${theme.colors.accent}` }} />
      )}
    </>
  );
};

export const Torchao: React.FC<SceneProps> = (props) => {
  const [l0, l1] = props.lines;
  return (
    <KernelLayout dur={props.dur} index={2} name="TorchAO" kind="PyTorch · INT4 · BF16"
      bullets={[
        { text: "PyTorch's 4-bit kernel (tinygemm)", at: wordAt(l0, "pytorch") },
        { text: "Reorders weights ahead of time, into the shape tensor cores like", at: wordAt(l0, "reorders") },
        { text: "Unpacks them right in registers", at: wordAt(l1, "unpacks") },
      ]}
      latencyUs={57} speedup={2.75} latencyAt={wordAt(l1, "fifty")}
      footnote="*Timed as the kernel only: excludes the FP16↔BF16 casts a real FP16 model would pay."
      diagram={<Diagram {...props} />} />
  );
};
