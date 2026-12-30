// The vertical range of the spectrum of a cube: autoscale, or two limits that the user types.
import { useState } from 'react';
import { significant } from '@/shared/lib/format';
import { valueRange } from '@/shared/plot/SpectrumPlot';
import type { Band } from '@/shared/plot/channels';
import { Button } from '@/shared/ui/button/Button';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { NumberField } from '@/shared/ui/field/NumberInput';
import { Caret } from '@/shared/ui/icons/signs';
import { DropPanel } from '@/shared/ui/overlay/DropPanel';
import styles from './SpectrumDisplay.module.css';

type Texts = [low: string, high: string];

export interface SpectrumRange {
  isAuto: boolean;
  setAuto: (isAuto: boolean) => void;
  // The texts in the fields of the two limits, and the function that sets them
  ends: Texts;
  type: (ends: Texts) => void;
  // The typed limits; null with autoscale, or while the two texts are not a valid range
  limits: [number, number] | null;
}

// values: The values of the spectrum; undefined until they are read.
// shown: The channels that are shown, whose values set the autoscale; null for all.
export function useSpectrumRange(
  values: (number | null)[] | undefined,
  shown: Band | null,
): SpectrumRange {
  const [isAuto, setAuto] = useState(true);
  const [typed, setTyped] = useState<Texts>(['', '']);
  const [low, high] = values ? valueRange(values, shown) : [];
  const own: Texts =
    low === undefined || high === undefined
      ? ['', '']
      : [significant(low, 3), significant(high, 3)];
  const [from, to] = typed.map((text) => (text.trim() === '' ? NaN : Number(text)));
  const isRange = Number.isFinite(from) && Number.isFinite(to) && to > from;
  return {
    isAuto,
    setAuto: (on) => {
      // The fields start from the range that is shown.
      if (!on) setTyped(own);
      setAuto(on);
    },
    ends: isAuto ? own : typed,
    type: setTyped,
    limits: !isAuto && isRange ? [from, to] : null,
  };
}

export function SpectrumDisplay({
  range: { isAuto, setAuto, ends, type },
  unit,
}: {
  range: SpectrumRange;
  unit: string;
}) {
  const [low, high] = ends;
  return (
    <DropPanel
      label="How the spectrum is shown"
      position="bottom-end"
      width={310}
      className={styles.panel}
      target={
        <Button kind="framed" title="How the spectrum is shown">
          Display
          <Caret />
        </Button>
      }
    >
      {() => (
        <>
          <h3>Spectrum</h3>
          <Checkbox
            checked={isAuto}
            label="Autoscale"
            title="The range of the values is that of the spectrum shown; off, it is the one typed"
            onChange={setAuto}
          />
          <div className={styles.range}>
            From
            <NumberField
              value={low}
              disabled={isAuto}
              label="The bottom of the values shown"
              onChange={(next) => type([next, high])}
            />
            to
            <NumberField
              value={high}
              disabled={isAuto}
              label="The top of the values shown"
              onChange={(next) => type([low, next])}
            />
            {unit && <span>{unit}</span>}
          </div>
        </>
      )}
    </DropPanel>
  );
}
