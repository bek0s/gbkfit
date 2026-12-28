// A parameter of a galaxy or a lens as a row of its sheet (see ui/rows):
// its title and unit (its name in its tooltip), a note under them, its
// value in its box, and a slider over its span (see naturalSpan). A value is settled as
// it is set (see settled); one that it cannot take stays as typed, marked.
// How a fit takes it (free or fixed, its limits) is set in the fit, not
// here.
import { useRef, useState, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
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
      title={title ?? name}
      titleProps={{ title: [param.desc, param.name].filter(Boolean).join('\n') }}
      unit={unitText(param.unit)}
      sub={note}
      current={current}
      box={box ?? <NumberInput value={value} label={name} valid={(v) => isValid(v, param)} allowed={rangeText(param.range)} onChange={set} onDone={again} />}
      beside={box === undefined && <Track at={placeIn(span, value)} label={name} onAt={(at) => set(valueIn(span, at))} />}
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
      className="sh-num sh-text gp-tie"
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

// The expression that a parameter follows, in the place of its value: as
// it is left, another, or a number, which it then has instead; emptied, or
// by Escape, as it was
export function ExpressionBox({ expression, label, bad = false, onText, onNumber }: { expression: string; label: string; bad?: boolean; onText: (expression: string) => void; onNumber: (value: number) => void }) {
  const [typed, setTyped] = useState<string | null>(null);
  const take = () => {
    const text = typed?.trim() ?? '';
    setTyped(null);
    if (text === '' || text === expression) return;
    if (Number.isNaN(Number(text))) onText(text);
    else onNumber(Number(text));
  };
  return (
    <input
      className="sh-num sh-text"
      aria-label={label}
      title={typed === null ? expression : undefined}
      value={typed ?? expression}
      data-bad={bad || undefined}
      spellCheck={false}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => setTyped(event.currentTarget.value)}
      onBlur={take}
      onKeyDown={(event) => {
        if (event.key === 'Escape') flushSync(() => setTyped(null));
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      }}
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
