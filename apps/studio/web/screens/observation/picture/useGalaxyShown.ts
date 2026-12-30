import { useMemo, useState } from 'react';
import { startKnobs, testGalaxy, type TestKnobs } from '@/entities/observation/testGalaxy';
import { usePiece } from '@/entities/piece/queries';
import type { Options } from '@/shared/lib/options';
import { useFirst } from '@/shared/lib/useFirst';
import type { Sampled } from './useSampled';

export type Offset = [x: number, y: number];

// The galaxy of the picture. It is the test galaxy, or a galaxy of the project with its saved
// values.
export interface GalaxyShown {
  // The name of the galaxy of the project; null for the test galaxy
  picked: string | null;
  // Picks another galaxy, which starts at its own position
  pick: (name: string | null) => void;
  // The knobs of the test galaxy; null until the field is known
  knobs: TestKnobs | null;
  setKnob: (key: keyof TestKnobs, value: number) => void;
  // How far the galaxy was dragged from its own position (arcsec); null if it was not dragged. The
  // position of the test galaxy is the centre of the field.
  shift: Offset | null;
  setShift: (shift: Offset) => void;
  // The galaxy to draw; null until it is known
  galaxy: DrawnGalaxy | null;
}

export interface DrawnGalaxy {
  options: Options;
  // The values of its parameters
  properties: Options;
  // The title of the galaxy in the request
  label: string;
}

export const TEST = 'test';

export function useGalaxyShown(
  project: string,
  { field, slit, channels }: Sampled,
  // Whether the observation sees lines, and not a continuum
  isInLines: boolean,
): GalaxyShown {
  const [picked, setPicked] = useState<string | null>(null);
  const [turned, setTurned] = useState<Partial<TestKnobs>>({});
  const [shift, setShift] = useState<Offset | null>(null);
  const [dx, dy] = shift ?? [0, 0];
  const width = fieldWidthOf(field);
  const start = useFirst(width === null ? undefined : startKnobs(width, slit?.position_angle));
  const knobs = useMemo(() => start && { ...start, ...turned }, [start, turned]) ?? null;

  const piece = usePiece(project, 'galaxies', picked).data;
  const galaxy = useMemo(() => {
    if (picked !== null)
      return piece
        ? { options: piece.content, properties: piece.values ?? {}, label: picked }
        : null;
    if (!field || !knobs) return null;
    // The test galaxy is at the centre of the field and of the channels
    const centre: Offset = [field.centre[0] + dx, field.centre[1] + dy];
    const vsys = channels ? (channels.first + channels.last) / 2 : 0;
    return { ...testGalaxy(knobs, centre, vsys, isInLines), label: TEST };
  }, [picked, field, knobs, channels, isInLines, piece, dx, dy]);
  return {
    picked,
    pick: (name) => {
      setPicked(name);
      setShift(null);
    },
    knobs,
    setKnob: (key, value) => setTurned((now) => ({ ...now, [key]: value })),
    shift,
    setShift,
    galaxy,
  };
}

// The width of a field (arcsec)
export const fieldWidthOf = (field: Sampled['field']): number | null =>
  field && Math.max(field.size[0], field.size[1]);
