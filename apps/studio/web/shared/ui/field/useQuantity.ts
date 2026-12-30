import { useState } from 'react';

// Split the text of a quantity, e.g. '2.5 Angstrom', into its number and its unit. If the text does
// not start with a number, all of it is the unit.
export function splitQuantity(text: string): [string, string] {
  const match = /^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*)$/.exec(text);
  return match ? [match[1], match[2].trim()] : ['', text.trim()];
}

// The number and the unit of a quantity that is saved as a text, and the functions that change
// them. If the text has no number, the whole text is given as the number, so that the box can show
// it as it is saved.
//
// The user can pick a unit before there is a number. The unit is then used for the next number.
// Before the user picks one, the unit is the first of the `preferred` units that the quantity can
// take, or else the first unit in `kinds`.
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
