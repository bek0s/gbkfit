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

// The least light of a region that gets a velocity, as a fraction of the brightest region. It is
// much lower than for pixels, because regions have any size and thus any light. Light below it is
// only a rounding error, and the galaxy is not in the region.
const ROUNDING = 1e-5;

export interface ObservedMap {
  map: SkyMap | undefined;
  // The cube that the map was measured from; undefined for other observations
  cube: EvaluatedItem | undefined;
  // Whether the map is of the model, or of the model with noise
  kind: 'model' | 'mock';
  isPending: boolean;
  // Whether the observation does not measure the quantity, e.g. because it has no moment map of it
  isLacking: boolean;
}

// The map of a quantity of a galaxy as an observation sees it. For a cube, the map is a moment,
// about the chosen line if there are several. For moment maps or an image, it is the map or the
// image itself. For regions, each region has one value, from its spectrum or its moments. If the
// observation has noise, only the signal above the noise is measured.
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
  // The item that the map comes from. Only one of the three is defined.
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
    // The values of the map, and the light at the same pixels or regions
    const read = (): [Float32Array | undefined, Float32Array | undefined] => {
      if (cube) return [ofCube?.get(MOMENT_OF[quantity]), ofCube?.get('moment0')];
      if (item) return [itemValues, lightValues];
      const maps = spectra && momentsOfRegions(spectra.values, spectra.velocities, spectra.floors);
      return [maps?.[quantity], maps?.intensity];
    };
    const [values, brightness] = read();
    if (!values) return undefined;

    const isLight = quantity === 'intensity';
    // The moments of noisy spectra are already without the noise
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
