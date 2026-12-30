import { clsx } from 'clsx';
import { freeOption, SEVERAL, withFreeOption } from '@/entities/parameter/elements';
import type { Param } from '@/entities/parameter/param';
import { limitsOf } from '@/entities/parameter/ranges';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import styles from './LimitInput.module.css';
import { paramTitle, numberOrNull, type End, type FitRowProps } from './row';

// The most characters that the box of a limit shows
const CHARS = 7;

// A limit of a free parameter. If the parameter has several values, it is the limit of all free
// ones. A fixed parameter has an empty place instead.
export function LimitBox({
  param,
  setting,
  property,
  path,
  end,
  onSet,
}: FitRowProps & { end: End }) {
  const isBad = useProblemsAt([...path, end]) === 'error';
  if (setting.kind !== 'free') return <span />;
  return (
    <LimitInput
      param={param}
      own={freeOption(property, end)}
      name={paramTitle(param)}
      end={end}
      isBad={isBad}
      onChange={(value) => onSet(withFreeOption(property, end, value))}
    />
  );
}

// The box of a limit. If it is empty, the limit is that of the description of the parameter, if
// there is one, which is shown faint.
export function LimitInput({
  param,
  own,
  name,
  end,
  isBad,
  onChange,
}: {
  param: Param;
  // The limit that the fit gives
  own: unknown;
  name: string;
  end: End;
  isBad: boolean;
  onChange: (value: number | undefined) => void;
}) {
  const isMin = end === 'min';
  const described = limitsOf(param, [null, null])[isMin ? 0 : 1];
  const placeholder = () => {
    if (own === SEVERAL) return SEVERAL;
    if (described !== null) return String(described);
    return isBad ? 'needed' : 'none';
  };
  const hint =
    described === null
      ? `No ${end}: type one to set it`
      : `The ${end} of its description: type another to change it`;
  return (
    <NumberInput
      className={clsx(styles.limit, isMin && styles.min)}
      value={numberOrNull(own) ?? undefined}
      label={`${isMin ? 'Min' : 'Max'} of ${name}`}
      placeholder={placeholder()}
      title={own === undefined && !isBad ? hint : undefined}
      chars={CHARS}
      settled
      invalid={isBad}
      onChange={onChange}
      onClear={() => own !== undefined && onChange(undefined)}
    />
  );
}
