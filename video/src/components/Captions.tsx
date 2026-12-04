// Subtitles: one caption per voice line, shown while that line plays.
import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { tween } from "./Motion";
import { theme } from "../theme";
import { scenes } from "../timing";

export const Captions: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const fade = Math.round(0.15 * fps);
  const hold = Math.round(theme.pace.gap * fps * 0.5);
  for (const s of scenes) {
    for (const l of s.lines) {
      const a = s.from + l.from;
      const b = a + l.dur + hold;
      if (frame < a - fade || frame > b) continue;
      const o = Math.min(tween(frame, a - fade, a, [0, 1]), 1 - tween(frame, b - fade, b, [0, 1], theme.ease.in));
      return (
        <div style={{ position: "absolute", left: 0, right: 0, bottom: 44, display: "flex", justifyContent: "center",
          opacity: o, transform: `translateY(${(1 - o) * 10}px)` }}>
          <div style={{ maxWidth: 1500, padding: "12px 28px", borderRadius: 14, background: "rgba(10,10,15,0.72)",
            border: `1px solid ${theme.colors.line}`, fontFamily: theme.fonts.body, fontWeight: 500, fontSize: 30,
            lineHeight: 1.35, color: theme.colors.text, textAlign: "center" }}>
            {l.cap}
          </div>
        </div>
      );
    }
  }
  return null;
};
