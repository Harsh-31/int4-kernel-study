// Final scene: the takeaway, and the next word arriving.
import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";
import { Breathe, Entrance, SceneShell, WordReveal, useSpringAt } from "../components/Motion";
import { Chip } from "../components/Ui";
import { heroGlow, theme } from "../theme";
import { SceneProps, wordAt } from "../timing";

export const Outro: React.FC<SceneProps> = ({ lines, dur }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const [l0, l1] = lines;
  const bytesAt = wordAt(l0, "fewest");
  const busyAt = wordAt(l0, "keeps");
  const nextAt = wordAt(l1, "next word");
  const next = useSpringAt(nextAt, "bouncy");
  const blink = Math.sin(frame / (0.25 * fps)) > 0 ? 1 : 0.15;
  return (
    <SceneShell dur={dur}>
      <AbsoluteFill style={{ alignItems: "center", justifyContent: "center", flexDirection: "column", gap: 40 }}>
        <WordReveal text="Same math. Five strategies." delay={l0.from} per={4} gap={26}
          style={{ fontFamily: theme.fonts.display, fontWeight: 700, fontSize: 110, letterSpacing: "-0.035em",
            color: theme.colors.text, justifyContent: "center" }} />
        <div style={{ display: "flex", gap: 24 }}>
          <Entrance delay={bytesAt} preset="snappy"><Chip style={{ fontSize: 32 }}>move the fewest bytes</Chip></Entrance>
          <Entrance delay={busyAt} preset="snappy"><Chip style={{ fontSize: 32 }}>keep the whole GPU busy</Chip></Entrance>
        </div>
        <Entrance delay={l1.from} style={{ marginTop: 50 }}>
          <Breathe amp={2}>
            <div style={{ display: "flex", alignItems: "center", gap: 20, fontFamily: theme.fonts.display, fontWeight: 600,
              fontSize: 64, color: theme.colors.textDim }}>
              <span>The GPU is fast</span>
              <span style={{ opacity: next, transform: `translateY(${(1 - next) * 30}px) scale(${0.8 + 0.2 * next})`,
                color: theme.colors.primary, textShadow: heroGlow }}>and</span>
              <div style={{ width: 6, height: 64, background: theme.colors.accent, opacity: blink }} />
            </div>
          </Breathe>
        </Entrance>
      </AbsoluteFill>
      <Entrance delay={nextAt + 8} style={{ position: "absolute", bottom: 150, left: 0, right: 0, textAlign: "center" }}>
        <div style={{ fontFamily: theme.fonts.mono, fontSize: 22, letterSpacing: "0.14em", textTransform: "uppercase",
          color: theme.colors.textFaint }}>INT4 Kernel Study · EE 451 Parallel and Distributed Computing</div>
      </Entrance>
    </SceneShell>
  );
};
