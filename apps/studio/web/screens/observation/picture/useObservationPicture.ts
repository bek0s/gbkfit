import { useState } from 'react';
import { useDefs } from '@/entities/library/queries';
import { seesLines } from '@/entities/observation/testGalaxy';
import type { Options } from '@/shared/lib/options';
import { useLast } from '@/shared/lib/useLast';
import { useGalaxyShown } from './useGalaxyShown';
import { evaluatedName, useObservedGalaxy } from './useObservedGalaxy';
import { useSampled, type SampledObservation } from './useSampled';

export type DrawnObservation = ReturnType<typeof useObservationPicture>;

// The state of the picture of an observation: the sampling, the galaxy that is shown, and the
// galaxy as the observation sees it
export function useObservationPicture({
  project,
  options,
  canDraw,
  measured,
}: {
  project: string;
  // The options in the editor; undefined until they are read
  options: Options | undefined;
  // Whether the observation has no error; null while this is not known
  canDraw: boolean | null;
  measured: SampledObservation;
}) {
  const { sampled, isReading } = useSampled(measured);
  const shown = useGalaxyShown(project, sampled, seesLines(options ?? {}, useDefs()));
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
    // Whether the sampling was not known yet at any time
    isReading,
    shown,
    observed,
    // Whether the picture has the noise of the observation, and whether the user wants the noise
    isNoisy,
    showNoise,
    setShowNoise,
    // The last known `canDraw`; undefined if it was never known
    couldDraw,
    // Whether the picture is out of date, because the observation has an error or could not be
    // drawn
    isWrong,
    // The placement of the galaxy, and the warnings of the library about the drawing. They are left
    // out if the drawing is out of date.
    placement: isCurrent ? last.placement : undefined,
    notes: isCurrent ? last.problems : [],
  };
}
