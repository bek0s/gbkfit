import {
  elementsOf,
  propertyOf,
  withFreedom,
  withFreeOption,
  withValue,
  type Element,
} from '@/entities/parameter/elements';
import type { Param } from '@/entities/parameter/param';
import { limitsOf } from '@/entities/parameter/ranges';
import { ValuesTable } from '@/features/parameters/ValuesTable';
import { significant } from '@/shared/lib/format';
import { isObject, type Options } from '@/shared/lib/options';
import { isValid } from '@/shared/lib/values';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import { FreeBox } from './FreeBox';
import { LimitInput } from './LimitInput';
import { paramTitle, numberOrNull, type ValueColumn, type FitRowProps } from './row';
import { unsetText } from './words';

// The most characters that the box of a value shows
const CHARS = 7;

// A table of the values of a parameter that has several. Each value has its limits and a box that
// says whether the fit frees it.
//
// The library gives a problem of an option for all values together. The boxes that are marked are
// those of the values that the problem can be about.
export function EachValue({ param, property, path, radii, onSet }: FitRowProps) {
  const elements = elementsOf(property, param);
  const isBadFixed = useProblemsAt(path, true) === 'error';
  const isBad = {
    value: useProblemsAt([...path, 'value']) === 'error',
    min: useProblemsAt([...path, 'min']) === 'error',
    max: useProblemsAt([...path, 'max']) === 'error',
  };
  if (elements === null) return null;
  const set = (i: number, element: Element) => onSet(propertyOf(elements.with(i, element)));
  const cells = (i: number) => {
    const element = elements[i];
    const free = isObject(element) ? element : null;
    const own = free ? (numberOrNull(free.value) ?? undefined) : (element as number);
    const isWrong = free
      ? isBad.value && isRefused(param, free, 'value')
      : isBadFixed && !isValid(element as number, param);
    const name = `${paramTitle(param)} ${radii ? `at ${significant(radii[i], 4)}″` : i + 1}`;
    return (
      <>
        <NumberInput
          value={property === undefined ? undefined : own}
          label={name}
          placeholder={unsetText(param, property, isWrong)}
          chars={CHARS}
          settled
          invalid={isWrong}
          onChange={(value) => set(i, withValue(element, value))}
        />
        {(['min', 'max'] as const).map((end) =>
          free ? (
            <LimitInput
              key={end}
              param={param}
              own={free[end]}
              name={name}
              end={end}
              isBad={isBad[end] && isRefused(param, free, end)}
              onChange={(value) => set(i, withFreeOption(free, end, value) as Element)}
            />
          ) : (
            <span key={end} />
          ),
        )}
        <FreeBox
          name={name}
          free={free !== null}
          onFree={(isFree) => onSet(withFreedom(property, param, isFree, i))}
        />
      </>
    );
  };
  return <ValuesTable size={param.size} radii={radii} cells={cells} />;
}

// Whether a problem of an option of the free values can be about this value. A value can be missing
// or out of its limits. A limit can be missing or on the wrong side of the other.
function isRefused(param: Param, element: Options, key: ValueColumn): boolean {
  const [min, max] = limitsOf(param, [numberOrNull(element.min), numberOrNull(element.max)]);
  if (key !== 'value')
    return (key === 'min' ? min : max) === null || (min !== null && max !== null && min >= max);
  const value = numberOrNull(element.value);
  return (
    value === null || !isValid(value, param) || value < (min ?? value) || value > (max ?? value)
  );
}
