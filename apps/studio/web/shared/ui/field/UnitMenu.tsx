import { useState } from 'react';
import { unitText } from '@/shared/lib/units';
import { Caret } from '../icons/signs';
import { Menu } from '../overlay/Menu';
import styles from './UnitMenu.module.css';

// The unit of a quantity, shown after the title of the row. A menu offers the usual units of each
// kind of quantity that the row can take, e.g. Angstrom and nm for a wavelength. Any other unit
// that the library can read is typed.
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
    <Menu
      label={label}
      width={200}
      // The last entry opens a field in the place of the menu, and that field takes the focus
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
        <button type="button" className={styles.unit} title={label}>
          {unitText(unit)}
          <Caret />
        </button>
      }
    />
  );
}

// A field to type a unit. The unit is set when the user presses Enter or leaves the field, and
// Escape keeps the old unit.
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
      className={styles.typed}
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
