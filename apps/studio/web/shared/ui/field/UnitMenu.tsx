import { useState } from 'react';
import { unitText } from '@/shared/lib/units';
import { Caret } from '../icons/signs';
import { Menu } from '../overlay/Menu';
import styles from './UnitMenu.module.css';

// The unit of a quantity, after the title of its row: a menu of those that
// its kinds take, e.g. of a wavelength Angstrom or nm. The library reads
// others too, which are typed.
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
      // Its last entry gives the focus to the field that takes its place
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

// A unit, typed: it is set as it is entered or left, and Escape leaves it as
// it was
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
