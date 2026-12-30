import { useState } from 'react';
import { seesLines } from '@/entities/observation/testGalaxy';
import type { Options } from '@/shared/lib/options';
import { useLast } from '@/shared/lib/useLast';
import { useGalaxyShown } from './useGalaxyShown';
import { evaluatedName, useObservedGalaxy } from './useObservedGalaxy';
import { useSampled, type SampledObservation } from './useSampled';

export type DrawnObservation = ReturnType<typeof useObservationPicture>;

// What the picture of an observation is of: where the observation measures, the galaxy that
// is shown, and this as the observation sees it
export function useObservationPicture({
  project,
  options,
  canDraw,
  measured,
}: {
  project: string;
  // As edited; undefined: not read
  options: Options | undefined;
  // Whether none of its problems is an error; null: not known yet
  canDraw: boolean | null;
  measured: SampledObservation;
}) {
  const { sampled, isReading } = useSampled(measured);
  const shown = useGalaxyShown(project, sampled, seesLines(options ?? {}));
  const [showNoise, setShowNoise] = useState(true);
  const isNoisy = options?.noise != null && showNoise;
  const couldDraw = useLast(canDraw ?? undefined);
  const observed = useObservedGalaxy({
    project,
    options,
    canDraw: couldDraw === true,
    shown,
    isNoisy,
  });
  const { last, failed } = observed;
  const isWrong = couldDraw === false || failed !== null;
  const isCurrent = !isWrong && last !== undefined && evaluatedName(last) === shown.galaxy?.label;
  return {
    options,
    sampled,
    // Whether where it measures is not known yet at all
    isReading,
    shown,
    observed,
    // Whether the mock data have the noise of the observation, and whether that is asked for
    isNoisy,
    showNoise,
    setShowNoise,
    // As last known; undefined: not yet
    couldDraw,
    // Whether the picture is not of the observation as it is, since this has an error or
    // could not be drawn
    isWrong,
    // What is said of the observation and the galaxy, if it is of them as they are: where
    // the galaxy is, and what the library notes as it draws them
    placement: isCurrent ? last.placement : undefined,
    notes: isCurrent ? last.problems : [],
  };
}
