import { unitText } from '@/shared/lib/units';
import { PlotKey } from '@/shared/plot/PlotKey';
import { SpectrumPlace, SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import styles from './ObservationPicture.module.css';
import type { SpectrumShown } from './useSpectrumShown';

// The values of an LSF on its own channels, whose width is `step` (km/s)
export interface LsfShown {
  values: number[];
  step: number;
}

// The spectrum of the picked pixel, position or region, with the LSF to scale
export function ObservedSpectrum({
  spectrum,
  unit,
  lsf,
  isStale,
}: {
  spectrum: SpectrumShown | undefined;
  unit: string;
  lsf: LsfShown | null;
  isStale: boolean;
}) {
  const curve = spectrum && lsf && lsf.values.length > 1 ? lsfCurve(spectrum, lsf) : undefined;
  return (
    <figure className={styles.spectrum} data-stale={isStale || undefined}>
      <FigureTitle
        title="Spectrum"
        about={[spectrum?.of, unitText(unit)].filter(Boolean).join(', ')}
      />
      {spectrum ? (
        <SpectrumPlot
          values={spectrum.values}
          spectral={spectrum.velocities}
          unit="km/s"
          curve={curve}
        />
      ) : (
        <SpectrumPlace />
      )}
      <PlotKey
        entries={[
          { label: 'as observed', colour: 'fg' },
          ...(curve ? [{ label: 'LSF', colour: 'cat5' }] : []),
        ]}
      />
    </figure>
  );
}

// The curve of an LSF over a spectrum. It is centred at the mean velocity of the light, and is
// nearly half as high as the peak of the spectrum.
function lsfCurve({ values, velocities }: SpectrumShown, lsf: LsfShown): [number, number][] {
  const light = values.map((v) => Math.max(0, v ?? 0));
  const total = light.reduce((sum, v) => sum + v, 0);
  const centre =
    total > 0
      ? light.reduce((sum, v, i) => sum + v * velocities[i], 0) / total
      : (velocities[0] + velocities[velocities.length - 1]) / 2;
  const scale = (0.45 * Math.max(...light)) / (Math.max(...lsf.values) || 1);
  const middle = (lsf.values.length - 1) / 2;
  return lsf.values.map((v, i) => [centre + (i - middle) * lsf.step, v * scale]);
}
