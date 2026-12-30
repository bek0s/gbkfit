import { useLsfDrawing } from '@/entities/response/queries';
import type { LsfRequest, LsfView } from '@/shared/api/contract';
import { widthAt } from '@/shared/lib/contour';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { useLastAnswer } from '@/shared/lib/useLast';
import { LevelWidth } from '@/shared/plot/ChannelMarks';
import { SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import { PictureBody } from '@/shared/ui/view/Picture';
import { FigureName, Undrawn } from './FigureName';
import styles from './LsfFigure.module.css';
import { SCALES, scaled, type ResponseScale } from './scale';

// How an LSF is drawn
export interface LsfDrawing {
  // null: what it needs is not known
  asked: LsfRequest | null;
  // That of its channels
  unit: string;
  // What is wrong with its options, which leaves its last drawing, dimmed
  error: string | null;
  // Why it cannot be drawn there, which leaves none
  wanting: string | null;
}

// The fewest channels it is shown across: one of fewer, e.g. narrower than a
// channel, all its light in one, is amid empty ones, as the spike it is
const FEWEST = 11;

// An LSF drawn by the server about its centre, or why it is not
export function LsfFigure({
  drawing,
  scale,
  problem,
}: {
  drawing: LsfDrawing;
  scale: ResponseScale;
  // What is wrong with what it is drawn on
  problem: string | null;
}) {
  const { asked, wanting } = drawing;
  const last = useLastAnswer(useLsfDrawing(asked));
  const lsf = wanting === null ? last.data : undefined;
  const error = drawing.error ?? (wanting === null ? (last.error?.message ?? null) : null);
  return (
    <PictureBody stale={error !== null}>
      <FigureName
        title="Along the spectrum"
        scale={scale}
        problem={problem}
        error={lsf ? error : null}
      />
      {lsf ? (
        <div className={styles.plot}>
          <LsfPlot lsf={lsf} scale={scale} />
        </div>
      ) : (
        <Undrawn error={error} text={wanting} />
      )}
    </PictureBody>
  );
}

// Its FWHM is marked where the server measured one: one narrower than a channel
// has none
function LsfPlot({ lsf, scale }: { lsf: LsfView; scale: ResponseScale }) {
  const { channel_width: step, fwhm } = lsf;
  const unit = unitText(lsf.unit);
  const { limits, half, faintest } = SCALES[scale];
  const beside = Array<number>(Math.max(0, Math.ceil((FEWEST - lsf.values.length) / 2))).fill(0);
  const values = [...beside, ...lsf.values, ...beside];
  const centre = Math.floor(values.length / 2);
  const peak = Math.max(...values);
  const reach = values.reduce(
    (most, v, i) => (v > peak * faintest ? Math.max(most, Math.abs(i - centre)) : most),
    Math.floor(FEWEST / 2),
  );
  const width = fwhm === null ? null : widthAt(values, peak / 2);
  return (
    <SpectrumPlot
      values={scaled(values, peak, scale)}
      spectral={values.map((_, i) => (i - centre) * step)}
      unit={unit}
      shown={[Math.max(0, centre - reach - 1), Math.min(values.length - 1, centre + reach + 1)]}
      limits={limits}
      hasZero={scale === 'linear'}
      marks={
        fwhm !== null &&
        width && (
          <LevelWidth
            level={half}
            from={width[0]}
            to={width[1]}
            label={`FWHM ${significant(fwhm, 3)} ${unit}`}
          />
        )
      }
    />
  );
}
