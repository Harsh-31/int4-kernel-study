import React from "react";
import { Composition } from "remotion";
import { Main } from "./Main";
import { theme } from "./theme";
import { TOTAL_FRAMES } from "./timing";

export const Root: React.FC = () => (
  <Composition id="KernelExplainer" component={Main} durationInFrames={TOTAL_FRAMES}
    fps={theme.size.fps} width={theme.size.w} height={theme.size.h} />
);
