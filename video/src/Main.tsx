// The full video: background, scenes in order, voice, SFX, captions, finishing layers.
import React from "react";
import { AbsoluteFill, Audio, Sequence, staticFile } from "remotion";
import { Captions } from "./components/Captions";
import { BgMesh, Grade, Grain, Vignette } from "./components/Layers";
import { Cublas } from "./scenes/Cublas";
import { Cuda } from "./scenes/Cuda";
import { Hook } from "./scenes/Hook";
import { Int4 } from "./scenes/Int4";
import { Marlin } from "./scenes/Marlin";
import { Outro } from "./scenes/Outro";
import { Scores } from "./scenes/Scores";
import { Torchao } from "./scenes/Torchao";
import { Triton } from "./scenes/Triton";
import { Word } from "./scenes/Word";
import { SceneProps, scenes } from "./timing";

const SCENES: Record<string, React.FC<SceneProps>> = {
  hook: Hook, word: Word, int4: Int4, cublas: Cublas, torchao: Torchao, marlin: Marlin,
  triton: Triton, cuda: Cuda, scores: Scores, outro: Outro,
};

export const Main: React.FC = () => (
  <AbsoluteFill>
    <BgMesh />
    {scenes.map((s, i) => {
      const Scene = SCENES[s.id];
      return (
        <Sequence key={s.id} from={s.from} durationInFrames={s.dur} name={s.id}>
          <Scene lines={s.lines} dur={s.dur} />
          {s.lines.map((l) => (
            <Sequence key={l.file} from={l.from} name={l.file}>
              <Audio src={staticFile(l.file)} />
            </Sequence>
          ))}
          {/* whoosh lands just before each scene's first element (skill rule: SFX 2-3 frames early) */}
          {i > 0 && <Audio src={staticFile("sfx/whoosh.wav")} volume={0.22} />}
        </Sequence>
      );
    })}
    <Audio src={staticFile("sfx/pad.wav")} volume={0.07} loop />
    <Captions />
    <Grade />
    <Grain />
    <Vignette />
  </AbsoluteFill>
);
