// Kernel 1: cuBLAS FP16 — reads full-size weights, runs near the memory limit.
import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { DiagramTitle, KernelLayout } from "../components/KernelLayout";
import { Entrance, tween } from "../components/Motion";
import { Box } from "../components/Ui";
import { theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const ROWS = 5;
const COLS = 8;

const Diagram: React.FC<SceneProps> = ({ lines }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const [l0, l1] = lines;
  const sweepStart = l0.from + 20;
  const period = 1.1 * fps;
  const row = frame > sweepStart ? Math.floor(((frame - sweepStart) % period) / (period / ROWS)) : -1;
  const meterAt = wordAt(l1, "close");
  const fill = tween(frame, meterAt, meterAt + 30, [0, 0.893]);
  return (
    <>
      <DiagramTitle delay={10}>Reads every weight at full 16-bit size</DiagramTitle>
      {Array.from({ length: ROWS * COLS }).map((_, i) => {
        const r = Math.floor(i / COLS);
        const c = i % COLS;
        const on = r === row;
        return (
          <Entrance key={i} delay={10 + (r + c) * 1.2} preset="snappy" rise={14}
            style={{ position: "absolute", left: 56 + c * 106, top: 100 + r * 72 }}>
            <div style={{ width: 96, height: 62, borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "center",
              border: `1px solid ${on ? theme.colors.accent : theme.colors.lineHi}`,
              background: on ? "rgba(34,211,238,0.30)" : theme.colors.surfaceHi,
              fontFamily: theme.fonts.mono, fontSize: 20, color: on ? theme.colors.text : theme.colors.textDim }}>
              16b
            </div>
          </Entrance>
        );
      })}
      <Entrance delay={24}>
        <Box label="Tensor cores" sub="FP16 matrix units" active={row >= 0 ? 1 : 0}
          style={{ left: 56, top: 480, width: 848, height: 92 }} />
      </Entrance>
      <Entrance delay={meterAt - 4} style={{ position: "absolute", left: 56, top: 606, width: 848 }}>
        <div style={{ display: "flex", justifyContent: "space-between", fontFamily: theme.fonts.body, fontSize: 22,
          color: theme.colors.textDim, marginBottom: 10 }}>
          <span>memory bandwidth used</span>
          <span style={{ fontFamily: theme.fonts.mono, color: theme.colors.text }}>{Math.round(fill * 100)}% of peak</span>
        </div>
        <div style={{ height: 22, borderRadius: 11, background: theme.colors.surfaceHi, border: `1px solid ${theme.colors.line}` }}>
          <div style={{ height: "100%", width: `${fill * 100}%`, borderRadius: 11, background: theme.colors.accent }} />
        </div>
      </Entrance>
    </>
  );
};

export const Cublas: React.FC<SceneProps> = (props) => {
  const [l0, l1] = props.lines;
  return (
    <KernelLayout dur={props.dur} index={1} name="cuBLAS" kind="NVIDIA library · FP16"
      bullets={[
        { text: "NVIDIA's own library: our baseline", at: wordAt(l0, "NVIDIA") },
        { text: "Reads full 16-bit weights, no compression", at: wordAt(l1, "reads") },
        { text: "Already close to the memory speed limit", at: wordAt(l1, "close") },
      ]}
      latencyUs={158} speedup={1} latencyAt={wordAt(l1, "about")}
      diagram={<Diagram {...props} />} />
  );
};
