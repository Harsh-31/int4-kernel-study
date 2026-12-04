// Small styled building blocks shared by scenes.
import React from "react";
import { theme } from "../theme";

export const Chip: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({ children, style }) => (
  <div style={{ display: "inline-flex", alignItems: "center", gap: 10, padding: "10px 22px",
    borderRadius: 999, border: `1px solid ${theme.colors.lineHi}`, background: theme.colors.surfaceHi,
    color: theme.colors.text, fontFamily: theme.fonts.body, fontWeight: 500, fontSize: 26,
    whiteSpace: "nowrap", ...style }}>
    {children}
  </div>
);

export const Eyebrow: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({ children, style }) => (
  <div style={{ fontFamily: theme.fonts.mono, fontSize: 22, letterSpacing: "0.16em", textTransform: "uppercase",
    color: theme.colors.textDim, ...style }}>
    {children}
  </div>
);

export const Card: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({ children, style }) => (
  <div style={{ position: "absolute", borderRadius: 28, border: `1px solid ${theme.colors.line}`,
    background: `linear-gradient(180deg, ${theme.colors.surfaceHi}, ${theme.colors.surface})`,
    boxShadow: `0 40px 80px -30px ${theme.colors.shadow}`, overflow: "hidden", ...style }}>
    {children}
  </div>
);

/** A labelled box used in pipeline diagrams. */
export const Box: React.FC<{ label: string; sub?: string; style?: React.CSSProperties; active?: number }> =
  ({ label, sub, style, active = 0 }) => (
    <div style={{ position: "absolute", borderRadius: 18, display: "flex", flexDirection: "column",
      alignItems: "center", justifyContent: "center", gap: 6,
      border: `1px solid ${active > 0 ? theme.colors.accent : theme.colors.lineHi}`,
      background: active > 0 ? theme.colors.accentSoft : theme.colors.surfaceHi,
      fontFamily: theme.fonts.body, color: theme.colors.text, ...style }}>
      <div style={{ fontSize: 26, fontWeight: 600 }}>{label}</div>
      {sub && <div style={{ fontSize: 19, color: theme.colors.textDim, fontFamily: theme.fonts.mono }}>{sub}</div>}
    </div>
  );
