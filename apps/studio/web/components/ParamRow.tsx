// A parameter of a galaxy or a lens as a row of its sheet (see ui/rows):
// its title and unit, its name (or a note) under them, its value in its
// box, and a slider over its span (see naturalSpan). A value is settled as
// it is set (see settled); one that it cannot take stays as typed, marked.
// How a fit takes it (free or fixed, its limits) is set in the fit, not
// here.
import { useRef, useState, type ReactNode } from 'react';
import { naturalSpan, type Param } from './params';
import { NumberInput, Row, Track } from './ui/rows';
import { unitText } from './units';
import { isValid, rangeText, settled, snap } from './values';

// The span of a slider, kept as its value moves in it (one that followed
// the value would run away from a drag): found again as the value leaves
// it, as what it is of changes (of, e.g. the limits typed), or as asked
// (again, e.g. a value typed); kept for something else, if asked (keepFor,
// e.g. the limits as they are dragged)
export function useSpan(value: number, find: () => [number, number], of: string): { span: [number, number]; again: () => void; keepFor: (of: string) => void } {
  const [kept, setKept] = useState<{ span: [number, number]; of: string; value: number } | null>(null);
  // (one found for a value that the parameter cannot take does not hold it)
  const holds = kept !== null && kept.of === of && (value === kept.value || (value >= kept.span[0] && value <= kept.span[1]));
  const span = holds ? kept.span : find();
  if (!holds) setKept({ span, of, value });
  return { span, again: () => setKept(null), keepFor: (next) => setKept({ span, of: next, value }) };
}

// The place of a value on a span, a fraction of it
export function placeIn(span: [number, number], value: number): number {
  return Math.max(0, Math.min(1, (value - span[0]) / (span[1] - span[0] || 1)));
}

// The value at a fraction of a span, rounded as a drag (see snap)
export function valueIn(span: [number, number], at: number): number {
  return snap(span[0] + at * (span[1] - span[0]), span);
}

export function ParamRow({
  param,
  value,
  field,
  title,
  note,
  current,
  box,
  onValue,
}: {
  param: Param;
  value: number;
  // The half-width of the field of the view (arcsec), for the reach of the
  // sliders of lengths and positions
  field: number;
  // (else its own; e.g. a menu, of a distance)
  title?: ReactNode;
  // (in place of its name)
  note?: ReactNode;
  current?: boolean;
  // (in place of its box and its slider: e.g. its tie, as it is typed)
  box?: ReactNode;
  onValue: (value: number) => void;
}) {
  const { span, again } = useSpan(value, () => naturalSpan(param, value, field), String(field));
  const set = (v: number) => {
    const s = settled(v, param);
    if (s !== null) onValue(s);
  };
  const name = param.title ?? param.name;
  return (
    <Row
      title={<TitleOf title={title ?? name} unit={param.unit} />}
      titleProps={{ title: param.desc ?? undefined }}
      sub={note ?? param.name}
      current={current}
      wide={box !== undefined}
      box={box ?? <NumberInput value={value} label={name} valid={(v) => isValid(v, param)} allowed={rangeText(param.range)} onChange={set} onDone={again} />}
      tools={<Track at={placeIn(span, value)} label={name} onAt={(at) => set(valueIn(span, at))} />}
    />
  );
}

// The tie of a parameter as it is typed, in place of its box: set by
// Enter, or as it is left; by Escape, left as it was (null)
export function TieBox({ expression, onDone }: { expression: string; onDone: (expression: string | null) => void }) {
  const [text, setText] = useState(expression);
  const escaped = useRef(false);
  return (
    <input
      className="sh-num gp-tie"
      autoFocus
      value={text}
      placeholder="e.g. gas_incl"
      onChange={(event) => setText(event.currentTarget.value)}
      onBlur={() => onDone(escaped.current ? null : text.trim() || null)}
      onKeyDown={(event) => {
        escaped.current = event.key === 'Escape';
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      }}
      aria-label="Its tie"
    />
  );
}

// The title of a parameter with its unit after it, smaller
export function TitleOf({ title, unit }: { title: ReactNode; unit: string | null }) {
  const text = unitText(unit);
  return (
    <>
      {title}
      {text && <i>{text}</i>}
    </>
  );
}
