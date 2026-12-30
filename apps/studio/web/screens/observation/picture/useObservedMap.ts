import { useMemo } from 'react';
import { lineShown, MOMENTS_SNR, unitOfMoment } from '@/entities/dataset/moments';
import { pixelsOf } from '@/entities/evaluation/items';
import { LEAST_LIGHT, whereBright } from '@/entities/evaluation/light';
import { useView, type Evaluated } from '@/entities/evaluation/queries';
import { drawnKindOf } from '@/entities/observation/kinds';
import {
  finerFrame,
  momentsOfRegions,
  onPixels,
  type InRegions,
} from '@/entities/observation/regions';
import type { EvaluatedItem, MomentName } from '@/shared/api/contract';
import { skyFrameOf } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import type { SeenQuantity } from './quantities';
import type { SkyMap } from './skyMap';
import { itemOf, useValues, type Spectra } from './useObservedSpectra';

const MOMENT_OF: Record<SeenQuantity, MomentName> = {
  intensity: 'moment0',
  velocity: 'moment1',
  dispersion: 'moment2',
};

// The same of regions, which are of any size and so of any light: what is below it
// is the rounding of a galaxy that is not in them
const ROUNDING = 1e-5;

export interface ObservedMap {
  map: SkyMap | undefined;
  // The cube whose moments it is of
  cube: EvaluatedItem | undefined;
  // Which of its arrays it is of
  kind: 'model' | 'mock';
  isPending: boolean;
  // Whether the observation does not measure the quantity, as moment maps without
  // the moment of its order do not
  isLacking: boolean;
}

// The map of a quantity of a galaxy as an observation sees it: of the moments of its
// cube, about the line chosen of several; of its moment maps, or its image; or of
// its regions, each of one value, of its spectra or its moments. With its noise it
// is as the observation would measure it, of the signal above the noise.
export function useObservedMap({
  observed,
  isNoisy,
  quantity,
  line,
  inRegions,
  spectra,
}: {
  observed: Evaluated | undefined;
  isNoisy: boolean;
  quantity: SeenQuantity;
  line: string | null;
  inRegions: InRegions | null;
  spectra: Spectra | undefined;
}): ObservedMap {
  const hasNoise = isNoisy && observed?.items.some(({ kinds }) => kinds.includes('mock')) === true;
  const kind = hasNoise ? 'mock' : 'model';
  const drawnKind = drawnKindOf(observed?.observation_type);
  const isOfItems = drawnKind?.measures === 'moments';
  const isOfRegions = drawnKind?.at === 'regions';
  const spectraItem = drawnKind?.measures === 'spectra' ? itemOf(observed, 'spectra') : undefined;
  // The one array that the map is of
  const cube = drawnKind?.at === 'pixels' ? spectraItem : undefined;
  const inSpectra = isOfRegions ? spectraItem : undefined;
  const item = isOfItems
    ? itemOf(observed, MOMENT_OF[quantity])
    : drawnKind?.measures === 'brightness' && quantity === 'intensity'
      ? itemOf(observed, 'brightness')
      : undefined;

  const moments = useView((cube && observed) ?? null, {
    view: 'moments',
    item: 'spectra',
    kinds: [kind],
    maps: Object.values(MOMENT_OF),
    seed_snr: hasNoise ? MOMENTS_SNR : 0,
    line: lineShown(observed?.lines ?? [], line),
    channels: null,
  });
  const ofCube = moments.isPlaceholderData ? undefined : moments.data?.of[kind];
  const light = isOfItems ? itemOf(observed, 'moment0') : undefined;
  const itemValues = useValues(observed, item, kind);
  const lightValues = useValues(observed, light, kind);

  const map = useMemo((): SkyMap | undefined => {
    const source = cube ?? item ?? inSpectra;
    const frame = skyFrameOf(observed?.sky ?? null);
    if (!source || !frame) return undefined;
    // The values of the map, and the light where they are
    const read = (): [Float32Array | undefined, Float32Array | undefined] => {
      if (cube) return [ofCube?.get(MOMENT_OF[quantity]), ofCube?.get('moment0')];
      if (item) return [itemValues, lightValues];
      const maps = spectra && momentsOfRegions(spectra.values, spectra.velocities, spectra.floors);
      return [maps?.[quantity], maps?.intensity];
    };
    const [values, brightness] = read();
    if (!values) return undefined;

    const isLight = quantity === 'intensity';
    // The moments of noisy spectra are already of their signal alone
    const isWhole = isLight || (hasNoise && !item);
    const shown = isWhole
      ? values
      : whereBright(values, brightness, isOfRegions ? ROUNDING : LEAST_LIGHT.observed);
    const about = {
      colours:
        quantity === 'velocity'
          ? (observed?.placement?.systemic_velocity ?? 'median')
          : 'sequential',
      zero: isLight,
      unit: !isLight ? 'km/s' : item ? unitText(item.unit) : unitOfMoment('moment0', source.unit),
    } as const;
    if (!isOfRegions) {
      const [nx, ny] = pixelsOf(source);
      return { values: shown, nx, ny, frame, ...about };
    }
    if (!inRegions) return undefined;
    const [nx, ny] = inRegions.pixels;
    return {
      values: onPixels(shown, inRegions.region),
      nx,
      ny,
      frame: finerFrame(frame, inRegions.finer),
      ...about,
    };
  }, [
    cube,
    item,
    inSpectra,
    isOfRegions,
    ofCube,
    itemValues,
    lightValues,
    quantity,
    observed,
    hasNoise,
    inRegions,
    spectra,
  ]);
  return {
    map,
    cube,
    kind,
    isPending: moments.isFetching,
    isLacking: isOfItems && item === undefined,
  };
}
