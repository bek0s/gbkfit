import { useMemo } from 'react';
import { magnificationOf, type Source } from '@/entities/lens/deflection';
import { placeIn, valueIn } from '@/features/parameters/ParamRow';
import type { LensDrawing } from '@/entities/lens/queries';
import { readable } from '@/shared/lib/format';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Slider } from '@/shared/ui/field/Slider';
import { Row } from '@/shared/ui/sheet/Row';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import styles from './TestSource.module.css';

// The largest size, in half-widths of the field
const LARGEST = 0.13;

// The numbers of the test source, and how many times the lens magnifies it
export function TestSource({
  view,
  source,
  onSource,
}: {
  view: LensDrawing;
  source: Source;
  onSource: (source: Source) => void;
}) {
  const magnification = useMemo(() => magnificationOf(view, source), [view, source]);
  const times = readable(magnification, 3);
  const edited = { source, onSource };
  const largest = LARGEST * view.half_width;
  const spanAbout = (centre: number): [number, number] => [
    centre - view.half_width / 2,
    centre + view.half_width / 2,
  ];
  return (
    <section className={styles.source} aria-label="The test source">
      <FigureTitle
        title="Test source"
        about={
          <span title="The light of its images in the field over its own">
            {times === '1' ? 'not magnified' : `magnified ${times} times`}
          </span>
        }
      />
      <SourceRow
        {...edited}
        of="size"
        title="Size σ"
        span={[largest / 50, largest]}
        valid={(value) => Number.isFinite(value) && value > 0}
        allowed="above 0"
      />
      <SourceRow {...edited} of="x" title="Position (x)" span={spanAbout(view.centre[0])} />
      <SourceRow {...edited} of="y" title="Position (y)" span={spanAbout(view.centre[1])} />
    </section>
  );
}

const SourceRow = ({
  source,
  onSource,
  of,
  title,
  span,
  valid,
  allowed,
}: {
  source: Source;
  onSource: (source: Source) => void;
  of: keyof Source;
  title: string;
  span: [number, number];
  valid?: (value: number) => boolean;
  allowed?: string;
}) => {
  const label = `The test source: ${title}`;
  const set = (value: number) => onSource({ ...source, [of]: value });
  return (
    <Row
      label={title}
      unit="″"
      control={
        <>
          <NumberInput
            value={source[of]}
            label={label}
            valid={valid}
            allowed={allowed}
            onChange={set}
          />
          <Slider
            at={placeIn(span, source[of])}
            label={label}
            onAt={(at) => set(valueIn(span, at))}
          />
        </>
      }
    />
  );
};
