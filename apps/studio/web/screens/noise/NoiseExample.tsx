// The picture of a noise model: an example of it, drawn by the library as
// it draws that of mock data (the noise of an observation of an image, less
// the image without it), and the distribution of its values, beside a
// Gaussian of their dispersion. The image is of an even light, for a noise
// of the signal, and has a PSF, for one that the instrument correlates. It
// has no channels: what correlates them is not in the example.
import { useMemo } from 'react';
import { useEvaluation, useView } from '@/entities/evaluation/queries';
import { withKey, type Options } from '@/entities/library/schema';
import { testGalaxy } from '@/entities/observation/testGalaxy';
import { significant } from '@/shared/lib/format';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { MapPanel } from '@/shared/map/MapPanel';
import { useMapLook } from '@/shared/map/useMapLook';
import { PlotKey } from '@/shared/plot/PlotKey';
import { SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { BeforeError, FigureTitle } from '@/shared/ui/view/FigureTitle';
import { Picture, PictureBody } from '@/shared/ui/view/Picture';
import styles from './NoiseExample.module.css';

// The pixels of the example along each side, the light in each (in the
// unit of the data), and the FWHM of the PSF of its instrument, in pixels
const SIZE = 64;
const LIGHT = 10;
const FWHM = 4;

// A galaxy far larger than the example, seen face-on: an even light
const { options: EVEN, properties } = testGalaxy(
  { inclination: 0, angle: 0, size: 1000 * SIZE, rotation: 0 },
  [0, 0],
  0,
  false,
);
const LIT = { ...properties, disk_rpt_a: LIGHT };

// The distribution: its bins, about, and how far it reaches (dispersions)
const BINS = 33;
const REACH = 4;

// (canDraw: whether its options have no errors; null: not known yet)
export function NoiseExample({
  project,
  options,
  canDraw,
}: {
  project: string;
  options: Options;
  canDraw: boolean | null;
}) {
  const observation = {
    type: 'pixel_brightness',
    size: SIZE,
    step: 1,
    instrument: { psf: { type: 'gauss', fwhm: FWHM } },
    noise: withKey(options, 'spectral_correlation', undefined),
  };
  const observed = useLastAnswer(
    useEvaluation(
      canDraw === true
        ? {
            kind: 'galaxy-through',
            project,
            content: EVEN,
            values: LIT,
            title: 'an example of the noise',
            observation,
            dataset: null,
            shift: [0, 0],
            with_mock: true,
          }
        : null,
    ),
  );
  const image = useLastAnswer(
    useView(observed.data ?? null, {
      view: 'planes',
      item: null,
      kinds: ['model', 'mock'],
      channel: 0,
    }),
  );
  const { model, mock } = image.data?.of ?? {};
  const values = useMemo(
    () => (model && mock ? mock.values.map((value, i) => value - model.values[i]) : undefined),
    [model, mock],
  );
  const look = useMapLook([SIZE, SIZE], null);
  const couldDraw = useLast(canDraw ?? undefined) ?? true;
  const error = (observed.error ?? image.error)?.message ?? null;
  if (!values) {
    return (
      <Picture label="An example of the noise">
        <Empty>
          {error ? <Failure>{error}</Failure> : couldDraw ? 'Drawing…' : 'Nothing to draw yet'}
        </Empty>
      </Picture>
    );
  }
  const sigma = dispersionOf(values);
  const isStale = !couldDraw || error !== null;
  return (
    <Picture label="An example of the noise" stale={isStale}>
      <PictureBody className={styles.body}>
        <MapPanel
          look={look}
          title="An example"
          about={
            isStale ? (
              <BeforeError why={error ?? 'The noise has an error'} />
            ) : (
              `${SIZE} × ${SIZE} pixels${options.type === 'poisson' ? ` of a light of ${LIGHT}` : ''}`
            )
          }
          map={{ values, unit: '' }}
          colours={{ range: [-3 * sigma, 3 * sigma], diverging: true, stretchKey: 'noise' }}
          label="An example of the noise"
        />
        <Distribution
          values={values}
          sigma={sigma}
          step={
            options.type === 'poisson'
              ? 1 / (typeof options.gain === 'number' ? options.gain : 1)
              : null
          }
        />
      </PictureBody>
    </Picture>
  );
}

// How many of the pixels have each value, in bins, and as a Gaussian of
// their dispersion would have them; of values a step apart (one count, in
// the unit of the data; null: of any), as many of them in every bin
function Distribution({
  values,
  sigma,
  step,
}: {
  values: Float32Array;
  sigma: number;
  step: number | null;
}) {
  const about = (2 * REACH * sigma) / BINS;
  const inBin = step ? Math.max(1, Math.round(about / step)) : 1;
  const width = step ? inBin * step : about;
  // (the middle of a bin: 0, or, of values a step apart, that of the bin
  // that starts at one of them)
  const middle = step ? values[0] + ((inBin - 1) / 2) * step : 0;
  const first = middle - Math.floor((middle + REACH * sigma) / width) * width;
  const counts = Array<number>(Math.floor((REACH * sigma - first) / width) + 1).fill(0);
  for (const value of values) {
    const bin = Math.round((value - first) / width);
    if (bin >= 0 && bin < counts.length) counts[bin] += 1;
  }
  const middles = counts.map((_, bin) => first + bin * width);
  const gaussian = (value: number) =>
    ((values.length * width) / (sigma * Math.sqrt(2 * Math.PI))) *
    Math.exp(-0.5 * (value / sigma) ** 2);
  const curve = Array.from({ length: 81 }, (_, i): [number, number] => {
    const value = (i / 40 - 1) * REACH * sigma;
    return [value, gaussian(value)];
  });
  return (
    <figure className={styles.values}>
      <FigureTitle title="Its values" about="number of pixels" />
      <SpectrumPlot
        values={counts}
        spectral={middles}
        unit="in the unit of the data"
        curve={curve}
        limits={[0, Math.max(...counts, gaussian(0))]}
      />
      <PlotKey
        entries={[
          { label: 'the example', colour: 'fg' },
          {
            label: `a Gaussian of its dispersion, ${significant(sigma, 3)}`,
            colour: 'cat5',
          },
        ]}
      />
    </figure>
  );
}

function dispersionOf(values: Float32Array): number {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return (
    Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length) || 1
  );
}
