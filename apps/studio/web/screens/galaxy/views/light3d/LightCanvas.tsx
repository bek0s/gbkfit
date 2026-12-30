// The light of a galaxy in 3D, as a glow that can be turned
import { useElementSize } from '@mantine/hooks';
import { useEffect, useEffectEvent, useMemo, useRef, useState } from 'react';
import type { GalaxyLight } from '@/entities/galaxy/lightIn3d';
import { rgb, useColourMap, useRamp } from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import type { Scale } from '@/shared/map/scale';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { ViewNote } from '../ViewNote';
import type { CloseUp } from './closeUp';
import styles from './LightCanvas.module.css';
import { backgroundOf, lightColours } from './lightColours';
import { lightScene, type LightScene } from './lightScene';

export default function LightCanvas({
  light,
  scale,
  onView,
}: {
  light: GalaxyLight;
  scale: Scale;
  // Tells what the view shows, when the user zooms or moves it
  onView: (view: CloseUp) => void;
}) {
  const { ref: box, width, height } = useElementSize();
  const holder = useRef<HTMLDivElement>(null);
  const [scene, setScene] = useState<LightScene | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const { stops } = useRamp();
  const choice = useColourMap();
  const page = useTokens().bg;
  const isLit = light.brightest > 0;
  const colours = useMemo(() => {
    const background = isLit ? backgroundOf(choice, stops, rgb(page)) : rgb(page);
    return lightColours(scale, stops, background);
  }, [scale, stops, choice, page, isLit]);
  const tellView = useEffectEvent(onView);

  useEffect(() => {
    if (!holder.current) return;
    let made: LightScene;
    try {
      made = lightScene(holder.current, (view) => tellView(view));
    } catch (error) {
      setFailed(error instanceof Error ? error.message : String(error));
      return;
    }
    setScene(made);
    return made.dispose;
  }, []);
  useEffect(() => scene?.show(light), [scene, light]);
  useEffect(() => scene?.colour(colours), [scene, colours]);
  useEffect(() => {
    if (width > 0 && height > 0) scene?.resize(width, height);
  }, [scene, width, height]);

  return (
    <div className={styles.volume} ref={box} title="Drag: turn · wheel: zoom">
      <div className={styles.canvas} ref={holder} data-drawing />
      {!isLit && <ViewNote>No light here</ViewNote>}
      {failed && (
        <Empty>
          <Failure>The 3d view needs WebGL2: {failed}</Failure>
        </Empty>
      )}
    </div>
  );
}
