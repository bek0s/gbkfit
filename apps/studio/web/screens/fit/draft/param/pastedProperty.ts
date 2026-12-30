import { elementsOf, propertyOf, withValue } from '@/entities/parameter/elements';
import type { Param } from '@/entities/parameter/param';
import { isObject } from '@/shared/lib/options';
import type { ValueColumn } from './row';

// The property of a parameter of several values with a column pasted, of its values or of
// a limit of the free ones, with a number for each or none; or why it cannot take them
export function withPasted(
  param: Param,
  property: unknown,
  column: ValueColumn,
  numbers: (number | undefined)[],
): { property: unknown } | { refused: string } | null {
  const elements = elementsOf(property, param);
  if (elements === null) return null;
  const next = [...elements];
  for (const [i, element] of elements.entries()) {
    const number = numbers[i];
    if (number === undefined) continue;
    if (column === 'value') next[i] = withValue(element, number);
    else if (isObject(element)) next[i] = { ...element, [column]: number };
    else return { refused: `Some of them are fixed: they have no ${column}` };
  }
  return { property: propertyOf(next) };
}
