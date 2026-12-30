import { elementsOf, propertyOf, withValue } from '@/entities/parameter/elements';
import type { Param } from '@/entities/parameter/param';
import { isObject } from '@/shared/lib/options';
import type { ValueColumn } from './row';

// The property of a parameter with several values after a column of numbers was pasted. The column
// is that of the values or of a limit of the free values. Where the column has no number, the value
// or limit stays. If the values cannot take the column, the answer says why.
//
// Null if the values are not set one by one.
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
