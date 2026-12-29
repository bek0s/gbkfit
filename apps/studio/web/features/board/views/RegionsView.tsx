// The spectra of the regions of an observation: a plot of each, some at a time
// if they are many, from the one whose number is typed.
import { unitText } from '@/shared/lib/units';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Stepper, ToolValue } from '@/shared/ui/view/ToolBar';
import styles from './RegionsView.module.css';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { mapped } from '../compared';
import { useRegionSpectra } from '../reads';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { SpectraFigure } from './SpectraFigure';

// The most plots at once, the least width of one and its height with its
// name (px)
const MOST = 12;
const LEAST = 340;
const HEIGHT = 250;

export function RegionsView({ models, several, marks, onMarks }: ViewProps) {
  const [item] = models[0].evaluated.items;
  const [nchannels, nregions] = item.shape;
  const { spectra, failed } = useRegionSpectra(models);
  // The spectrum of a region in the array of those of all
  const spectrumOf = (region: number) => (values: Float32Array) =>
    Array.from({ length: nchannels }, (_, c) => values[c * nregions + region]);
  const start = Math.min(marks.region, nregions - 1);
  const shown = Array.from({ length: Math.min(nregions - start, MOST) }, (_, k) => start + k);
  const showFrom = (region: number) =>
    onMarks({ region: Math.min(Math.max(region, 0), nregions - 1) });
  return (
    <>
      <BoardBar>
        {nregions > MOST && (
          <Stepper
            text={
              <ToolValue>
                Regions
                <NumberInput
                  value={start + 1}
                  label="The number of the first region shown"
                  settled
                  onChange={(number) => showFrom(Math.round(number) - 1)}
                />
                to {start + shown.length} of {nregions}
              </ToolValue>
            }
            before="The regions before"
            after="The regions after"
            onBefore={start > 0 ? () => showFrom(start - MOST) : undefined}
            onAfter={start + MOST < nregions ? () => showFrom(start + MOST) : undefined}
          />
        )}
      </BoardBar>
      <BoardBody rolls failed={failed} caption={captionOf(models, several)}>
        {() => (
          <div
            className={styles.regions}
            style={{ gridTemplateColumns: `repeat(auto-fill, minmax(min(100%, ${LEAST}px), 1fr))` }}
          >
            {shown.map((region) => (
              <SpectraFigure
                key={region}
                models={models}
                item={item}
                spectra={mapped(spectra, spectrumOf(region))}
                title={`Region ${region + 1}`}
                about={unitText(item.unit)}
                height={HEIGHT}
                label={`The spectrum of region ${region + 1}`}
                place={[`Region ${region + 1}`]}
              />
            ))}
          </div>
        )}
      </BoardBody>
    </>
  );
}
