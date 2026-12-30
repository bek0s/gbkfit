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

// The request for the drawing of an LSF, and the reasons why there is none
export interface LsfDrawing {
  // null if something that the drawing needs is not known
  asked: LsfRequest | null;
  // The unit of the channels
  unit: string;
  // An error of the options. The last drawing stays, dimmed.
  error: string | null;
  // Why the LSF cannot be drawn on the chosen channels. No drawing is shown then.
  wanting: string | null;
}

// The fewest channels that the plot shows. An LSF with fewer channels gets empty channels on both
// sides, so that e.g. an LSF that is narrower than a channel looks like a spike.
const FEWEST = 11;

// The plot of an LSF, or the reason why it cannot be drawn
export function LsfFigure({
  drawing,
  scale,
  problem,
}: {
  drawing: LsfDrawing;
  scale: ResponseScale;
  // Why the chosen channels cannot be used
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

// The FWHM is marked only if the server has measured it. An LSF that is narrower than a channel has
// no FWHM.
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
