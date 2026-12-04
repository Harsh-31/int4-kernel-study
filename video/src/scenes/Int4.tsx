// Scene 3: the bottleneck is memory, so shrink weights from 16 to 4 bits.
import React from "react";
import { useCurrentFrame } from "remotion";
import { Breathe, Entrance, SceneShell, tween, useSpringAt } from "../components/Motion";
import { Box, Chip, Eyebrow } from "../components/Ui";
import { heroGlow, theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

const PIPE_X0 = 640;
const PIPE_X1 = 1280;
const PIPE_Y = 560;

// Packets flowing through the memory pipe. `w` = packet width, `gapPx` = spacing.
const Stream: React.FC<{ w: number; gapPx: number; opacity: number; label?: string }> = ({ w, gapPx, opacity, label }) => {
  const frame = useCurrentFrame();
  const span = PIPE_X1 - PIPE_X0;
  const n = Math.ceil(span / gapPx) + 1;
  return (
    <>
      {Array.from({ length: n }).map((_, i) => {
        const x = (frame * 4 + i * gapPx) % (n * gapPx);
        if (x > span - w) return null;
        return (
          <div key={i} style={{ position: "absolute", left: PIPE_X0 + x, top: PIPE_Y - 22, width: w, height: 44,
            borderRadius: 8, background: theme.colors.accent, opacity: opacity * 0.85,
            display: "flex", alignItems: "center", justifyContent: "center",
            fontFamily: theme.fonts.mono, fontSize: 18, color: theme.colors.bg, fontWeight: 600 }}>
            {label}
          </div>
        );
      })}
    </>
  );
};

const Bits: React.FC<{ n: number; on: number[] }> = ({ n, on }) => (
  <div style={{ display: "flex", gap: 5 }}>
    {Array.from({ length: n }).map((_, i) => (
      <div key={i} style={{ width: 28, height: 40, borderRadius: 6, border: `1px solid ${theme.colors.accent}`,
        background: on.includes(i) ? theme.colors.accent : "transparent" }} />
    ))}
  </div>
);

export const Int4: React.FC<SceneProps> = ({ lines, dur }) => {
  const frame = useCurrentFrame();
  const [l0, l1] = lines;
  const slowAt = wordAt(l0, "moving");
  const shrinkAt = wordAt(l1, "shrink");
  const shrink = useSpringAt(shrinkAt + 6, "smooth");
  const lessAt = wordAt(l1, "four times");
  const unpackAt = wordAt(l1, "unpacked");
  const busy = tween(frame, lessAt, lessAt + 20, [0, 1]);

  return (
    <SceneShell dur={dur}>
      <Eyebrow style={{ position: "absolute", left: theme.size.margin, top: 70 }}>The real bottleneck</Eyebrow>

      {/* Memory */}
      <Entrance delay={l0.from} style={{ position: "absolute", left: 180, top: 330 }}>
        <Box label="Memory" sub="all the weights" style={{ position: "relative", width: 460, height: 460, justifyContent: "flex-end", paddingBottom: 26 }} />
        {Array.from({ length: 7 }).map((_, r) => (
          <div key={r} style={{ position: "absolute", left: 40, top: 36 + r * 44, width: 380, height: 30, borderRadius: 6,
            background: theme.colors.accentSoft, border: `1px solid ${theme.colors.accent}55` }} />
        ))}
      </Entrance>

      {/* Pipe */}
      <Entrance delay={l0.from + 8} style={{ position: "absolute", left: PIPE_X0, top: PIPE_Y - 34 }}>
        <div style={{ width: PIPE_X1 - PIPE_X0, height: 68, borderRadius: 34, border: `1px solid ${theme.colors.lineHi}`,
          background: "rgba(255,255,255,0.03)" }} />
      </Entrance>
      {frame > l0.from + 10 && <Stream w={78} gapPx={190} opacity={1 - shrink} label="16b" />}
      {frame > shrinkAt && <Stream w={19} gapPx={47} opacity={shrink} />}
      <Entrance delay={slowAt} style={{ position: "absolute", left: PIPE_X0, width: PIPE_X1 - PIPE_X0, top: PIPE_Y + 56, textAlign: "center" }}>
        <div style={{ fontFamily: theme.fonts.body, fontSize: 26, color: theme.colors.textDim }}>
          memory → cores: <span style={{ color: theme.colors.text }}>this is the slow part</span>
        </div>
      </Entrance>

      {/* Compute cores: idle until the weights arrive faster */}
      <Entrance delay={l0.from + 4} style={{ position: "absolute", left: 1280, top: 330 }}>
        <Box label="Compute cores" sub={busy > 0.5 ? "busy" : "waiting…"} active={busy}
          style={{ position: "relative", width: 460, height: 460, justifyContent: "flex-end", paddingBottom: 26 }} />
        <div style={{ position: "absolute", left: 70, top: 50, display: "grid", gridTemplateColumns: "repeat(4, 64px)", gap: 18 }}>
          {Array.from({ length: 16 }).map((_, i) => {
            const pulse = 0.5 + 0.5 * Math.sin(frame / 5 + i * 1.3);
            const idle = 0.12 + 0.06 * Math.sin(frame / 20 + i);
            return <div key={i} style={{ width: 64, height: 50, borderRadius: 8, border: `1px solid ${theme.colors.line}`,
              background: theme.colors.accent, opacity: idle * (1 - busy) + (0.25 + 0.5 * pulse) * busy }} />;
          })}
        </div>
      </Entrance>

      {/* 16-bit -> 4-bit */}
      <div style={{ position: "absolute", top: 170, left: 0, right: 0, display: "flex", justifyContent: "center", alignItems: "center", gap: 40 }}>
        <Entrance delay={shrinkAt - 4} preset="snappy">
          <div style={{ display: "flex", alignItems: "center", gap: 16, opacity: 1 - 0.5 * shrink }}>
            <span style={{ fontFamily: theme.fonts.mono, fontSize: 26, color: theme.colors.textDim }}>16 bits</span>
            <Bits n={16} on={[2, 3, 5, 6, 9, 11, 12, 15]} />
          </div>
        </Entrance>
        <Entrance delay={shrinkAt + 10} preset="bouncy">
          <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <span style={{ fontFamily: theme.fonts.display, fontSize: 40, color: theme.colors.textDim }}>→</span>
            <Bits n={4} on={[0, 2, 3]} />
            <span style={{ fontFamily: theme.fonts.mono, fontSize: 26, color: theme.colors.textDim }}>4 bits</span>
          </div>
        </Entrance>
      </div>
      <Entrance delay={lessAt} preset="bouncy" style={{ position: "absolute", top: 250, left: 0, right: 0, textAlign: "center" }}>
        <Breathe amp={2}>
          <div style={{ fontFamily: theme.fonts.display, fontWeight: 700, fontSize: 58, color: theme.colors.primary,
            textShadow: heroGlow, letterSpacing: "-0.02em" }}>4× less to read</div>
        </Breathe>
      </Entrance>

      <Entrance delay={unpackAt} preset="snappy" style={{ position: "absolute", left: 1280, top: 830, width: 460, display: "flex", justifyContent: "center" }}>
        <Chip style={{ fontFamily: theme.fonts.mono, fontSize: 25 }}>unpack: w = (q − 8) × scale</Chip>
      </Entrance>
    </SceneShell>
  );
};
