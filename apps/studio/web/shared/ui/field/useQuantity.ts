import { useState } from 'react';

// The number and the unit of the text of a quantity (e.g. '2.5 Angstrom');
// a text that does not start with a number is all unit
export function splitQuantity(text: string): [string, string] {
  const match = /^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*)$/.exec(text);
  return match ? [match[1], match[2].trim()] : ['', text.trim()];
}

// The number and the unit of a quantity of a text (none: undefined), and
// what sets each. Of a text without a number, the text is in its place, for
// its box to show as it is. The unit picked while there is no number is that of the
// number typed next; before any is picked, the first of those preferred
// that it takes, else the first that it takes.
export function useQuantity(
  text: string | undefined,
  kinds: Record<string, string[]>,
  onChange: (text: string | undefined) => void,
  preferred: string[] = [],
) {
  const [picked, setPicked] = useState<string | null>(null);
  const [number, rest] = splitQuantity(text ?? '');
  const given = number === '' ? '' : rest;
  const units = Object.values(kinds).flat();
  const squash = (unit: string) => unit.replace(/\s+/g, '');
  const unit =
    given ||
    picked ||
    units.find((each) => preferred.some((p) => squash(p) === squash(each))) ||
    units[0] ||
    '';
  return {
    number: number === '' ? rest || undefined : Number(number),
    unit,
    setNumber: (next: number | undefined) =>
      onChange(next === undefined ? undefined : `${next} ${unit}`.trim()),
    setUnit: (next: string) => (number === '' ? setPicked(next) : onChange(`${number} ${next}`)),
  };
}
