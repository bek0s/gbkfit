import { withFreeOption } from '@/entities/parameter/elements';
import { limitedSpan, limitsOf, naturalSpan } from '@/entities/parameter/ranges';
import { withValues } from '@/entities/parameter/setting';
import { useSpan } from '@/features/parameters/ParamRow';
import { placeIn, SpanSlider, valueIn } from '@/features/parameters/SpanSlider';
import { isValid } from '@/shared/lib/values';
import { dragsAlong, trackPlace } from '@/shared/ui/field/Slider';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import styles from './LimitTrack.module.css';
import { limitsInFit, paramTitle, type End, type FitRowProps } from './row';

type Limits = [min: number | null, max: number | null];

// The slider of a parameter. For a fixed parameter, it covers the natural span of the parameter.
// For a free one, it covers a span about the limits. The limits are walls that can be dragged too,
// and the zone between them is coloured. The value stays between the walls, and a wall stays on its
// side of the value.
export function LimitTrack({
  param,
  setting,
  property,
  field,
  path,
  value,
  onSet,
}: FitRowProps & { value: number }) {
  const isFree = setting.kind === 'free';
  const [min, max]: Limits = isFree ? limitsInFit(param, property) : [null, null];
  const [least, most] = limitsOf(param, [null, null]);
  const isBad = useProblemsAt([...path, 'value']) === 'error';
  // The span changes when a limit is typed, but not while its wall is dragged
  const keyOf = (limits: Limits) => [field, ...(isFree ? limits : [])].join();
  const { span, keepFor } = useSpan(
    value,
    () =>
      isFree ? limitedSpan(param, value, [min, max], field) : naturalSpan(param, value, field),
    keyOf([min, max]),
  );
  const drag = (to: number) => {
    const kept = Math.min(Math.max(to, min ?? to), max ?? to);
    if (isValid(kept, param)) onSet(withValues(property, param, [kept]));
  };
  const dragWall = (end: End, to: number) => {
    const valid = Math.min(Math.max(to, least ?? to), most ?? to);
    const limit = end === 'min' ? Math.min(valid, value) : Math.max(valid, value);
    keepFor(keyOf(end === 'min' ? [limit, max] : [min, limit]));
    onSet(withFreeOption(property, end, limit));
  };
  const wall = (end: End, limit: number | null) =>
    limit !== null && (
      <div
        className={styles.wall}
        title={`Drag the ${end}`}
        style={{ left: trackPlace(placeIn(span, limit)) }}
        {...dragsAlong((at) => dragWall(end, valueIn(span, at)))}
      />
    );
  return (
    <div className={styles.track} data-free={isFree || undefined} data-bad={isBad || undefined}>
      <SpanSlider span={span} value={value} label={paramTitle(param)} onChange={drag}>
        {isFree && (
          <div
            className={styles.zone}
            style={{
              left: min === null ? 0 : trackPlace(placeIn(span, min)),
              right: max === null ? 0 : trackPlace(1 - placeIn(span, max)),
            }}
          />
        )}
        {wall('min', min)}
        {wall('max', max)}
      </SpanSlider>
    </div>
  );
}
