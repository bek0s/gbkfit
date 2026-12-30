// The picture of a noise model: an example of the noise, and the distribution of its values with a
// Gaussian of the same dispersion. The library draws the example in the same way as the noise of
// mock data. It evaluates an image with and without noise, and the example is the difference. The
// image has an even light, because some noise depends on the signal. It has a PSF, because the
// instrument can correlate the noise. It has no channels, so that the example does not show a
// correlation of the channels.
import { useMemo } from 'react';
import { useEvaluation, useView } from '@/entities/evaluation/queries';
import { testGalaxy } from '@/entities/observation/testGalaxy';
import { significant } from '@/shared/lib/format';
import { withKey, type Options } from '@/shared/lib/options';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { MapPanel } from '@/shared/map/MapPanel';
import { useMapLook } from '@/shared/map/useMapLook';
import { PlotKey } from '@/shared/plot/PlotKey';
import { SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { BeforeError, FigureTitle } from '@/shared/ui/view/FigureTitle';
import { Picture, PictureBody } from '@/shared/ui/view/Picture';
import { histogramOf, REACH } from './histogram';
import styles from './NoiseExample.module.css';

// The number of pixels along each side of the example, the light in each pixel (in the unit of the
// data), and the FWHM of the PSF of the instrument (in pixels)
const SIZE = 64;
const LIGHT = 10;
const FWHM = 4;

// A face-on galaxy that is much larger than the example, which gives an even light
const { options: EVEN, properties } = testGalaxy(
  { inclination: 0, angle: 0, size: 1000 * SIZE, rotation: 0 },
  [0, 0],
  0,
  false,
);
const LIT = { ...properties, disk_rpt_a: LIGHT };

// `canDraw` says whether the options have no error; null while this is not known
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

// The histogram of the values of the pixels, with the Gaussian of the same dispersion
function Distribution({
  values,
  sigma,
  step,
}: {
  values: Float32Array;
  sigma: number;
  // The step between possible values, which is one count in the unit of the data; null if the
  // values can be any number
  step: number | null;
}) {
  const { middles, counts, width } = histogramOf(values, sigma, step);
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
