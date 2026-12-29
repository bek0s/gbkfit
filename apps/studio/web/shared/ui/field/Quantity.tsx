// A quantity in a row of a sheet (see ui/field/fields): its number in
// the box, its unit after the title, a menu of those that its kinds
// take (e.g. of wavelength: Angstrom, nm, ...; the library reads others
// too, typed). Its text (e.g. '2.5 Angstrom') is what the
// configurations hold.
import { useState } from 'react';
import { unitText } from '@/shared/lib/units';
import { Caret } from '../button/buttons';
import { DropMenu } from '../overlay/overlays';
import { splitQuantity } from './inputs';

// The number and the unit of a quantity of a text (none: undefined), and
// what sets each. The unit picked while there is no number is that of the
// number typed next; before any is picked, the first of those preferred
// that it takes, else the first that it takes.
export function useQuantity(
  text: string | undefined,
  kinds: Record<string, string[]>,
  onChange: (text: string | undefined) => void,
  preferred: string[] = [],
) {
  const [picked, setPicked] = useState<string | null>(null);
  const [number, given] = splitQuantity(text ?? '');
  const units = Object.values(kinds).flat();
  const squash = (unit: string) => unit.replace(/\s+/g, '');
  const unit =
    given ||
    picked ||
    units.find((each) => preferred.some((p) => squash(p) === squash(each))) ||
    units[0] ||
    '';
  return {
    number: number === '' ? undefined : Number(number),
    unit,
    setNumber: (next: number | undefined) =>
      onChange(next === undefined ? undefined : `${next} ${unit}`.trim()),
    setUnit: (next: string) => (number === '' ? setPicked(next) : onChange(`${number} ${next}`)),
  };
}

export function UnitMenu({
  label,
  unit,
  kinds,
  onChange,
}: {
  label: string;
  unit: string;
  kinds: Record<string, string[]>;
  onChange: (unit: string) => void;
}) {
  const [typing, setTyping] = useState(false);
  if (typing)
    return (
      <UnitField label={label} unit={unit} onChange={onChange} onDone={() => setTyping(false)} />
    );
  return (
    <DropMenu
      label={label}
      width={200}
      // (its last entry gives the focus to the field that takes its place)
      returnFocus={false}
      entries={[
        ...Object.entries(kinds).flatMap(([kind, units]) => [
          { section: kind },
          ...units.map((each) => ({
            label: unitText(each),
            current: each === unit,
            onClick: () => onChange(each),
          })),
        ]),
        { line: true },
        { label: 'Other…', onClick: () => setTyping(true) },
      ]}
      target={
        <button type="button" className="unit-pick" title={label}>
          {unitText(unit)}
          <Caret />
        </button>
      }
    />
  );
}

// A unit, typed: set as it is entered or left; Escape: as it was
function UnitField({
  label,
  unit,
  onChange,
  onDone,
}: {
  label: string;
  unit: string;
  onChange: (unit: string) => void;
  onDone: () => void;
}) {
  const [text, setText] = useState(unit);
  return (
    <input
      className="unit-field"
      aria-label={label}
      value={text}
      autoFocus
      spellCheck={false}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => setText(event.target.value)}
      onBlur={() => {
        const next = text.trim();
        if (next !== '' && next !== unit) onChange(next);
        onDone();
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') event.currentTarget.blur();
        if (event.key === 'Escape') onDone();
      }}
    />
  );
}
