// The rows of the sheets of the screens that edit a model (of a lens, of
// a galaxy), on one grid for the whole sheet, so that every value starts
// at one edge: what a row is (its title, and a note under it), its value
// in a box, and its unit; and what the rows hold: numbers, typed or
// dragged, tracks and choices.
import { useRef, useState, type HTMLAttributes, type ReactNode, type Ref } from 'react';
import { flushSync } from 'react-dom';
import { fitted } from '../format';
import { snap } from '../values';
import { DropMenu, type MenuEntry } from './overlays';
import { useRefusal } from './refused';

// A row: what it is (its title, and a line under it), its box, its unit
// and its pill, or what changes it (tools, e.g. a slider) in their place,
// or its box across them (wide), or across its unit alone (wideBox, e.g. a
// choice of long titles); what it holds across the row under them. One
// that opens (onOpen) is opened by a click on it, but on what it holds
// that takes a click (its box, its pill, its slider).
export function Row({
  title,
  titleProps,
  sub,
  box,
  unit,
  pill,
  tools,
  wide,
  wideBox,
  open,
  onOpen,
  current,
  className,
  ref,
  children,
  ...rest
}: {
  title: ReactNode;
  // (of its title: e.g. what drags its value, a tooltip)
  titleProps?: HTMLAttributes<HTMLElement>;
  sub?: ReactNode;
  box?: ReactNode;
  unit?: ReactNode;
  pill?: ReactNode;
  tools?: ReactNode;
  wide?: boolean;
  wideBox?: boolean;
  open?: boolean;
  onOpen?: () => void;
  // (the row the keys act on, in a list)
  current?: boolean;
  className?: string;
  ref?: Ref<HTMLDivElement>;
  children?: ReactNode;
} & Omit<HTMLAttributes<HTMLDivElement>, 'title' | 'onClick'>) {
  return (
    <div
      {...rest}
      ref={ref}
      className={['sh-row', onOpen && 'sh-opens', className].filter(Boolean).join(' ')}
      data-open={open || undefined}
      data-current={current || undefined}
      onClick={
        onOpen &&
        ((event) => {
          if (!(event.target as HTMLElement).closest('input, button, textarea, .sh-track')) onOpen();
        })
      }
    >
      <div className="sh-title">
        <b {...titleProps}>{title}</b>
        {sub && <small>{sub}</small>}
      </div>
      {wide ? (
        <div className="sh-wide">{box}</div>
      ) : wideBox ? (
        <>
          <div className="sh-wide-box">{box}</div>
          {pill || <span className="sh-pill-room" />}
        </>
      ) : (
        <>
          {box || <span />}
          {tools !== undefined ? (
            <span className="sh-tools">{tools}</span>
          ) : (
            <>
              {/* (a unit longer than its cell cut, all of it in its tooltip) */}
              <span className="sh-unit" title={typeof unit === 'string' && unit.length > 6 ? unit : undefined}>
                {unit}
              </span>
              {/* (the room of a pill, which a sheet without pills drops) */}
              {pill || <span className="sh-pill-room" />}
            </>
          )}
        </>
      )}
      {children}
    </div>
  );
}

// The characters a number box shows of its value, at most (see fitted)
const BOX_CHARS = 9;

// A number, typed: a click (or Tab) selects it, whole, to type another
// over it; set as it is typed once it is a valid one (not before: e.g. not
// 0 on the way to 0.5), cleared once typed away, if it can be; Enter keeps
// it, Escape puts back the value it had as it took the focus (both leave
// it); or, settled, set only as it is left (of a value whose every change
// costs, e.g. the number of rings, which resamples the values of each:
// not 3 on the way to 30), Escape dropping what is typed. What is left
// and is no valid value stays as typed, marked, and the value is the one
// before it; it is an error of the screen (see refused).
// Shown to 6 digits, small and large ones with an exponent (see
// significant), fewer if they do not fit the box (see fitted; its value is
// kept whole, and says so in its tooltip)
export function NumberInput({
  value,
  label,
  onChange,
  onClear,
  onDone,
  placeholder,
  valid = Number.isFinite,
  allowed = 'a number',
  settled = false,
  chars = BOX_CHARS,
  bad = false,
  title,
  disabled,
  className,
}: {
  value: number | undefined;
  label: string;
  onChange: (value: number) => void;
  onClear?: () => void;
  // (as it is left)
  onDone?: () => void;
  placeholder?: string;
  valid?: (value: number) => boolean;
  // (the valid values in words, e.g. '0 to 90')
  allowed?: string;
  settled?: boolean;
  chars?: number;
  // Whether its value has a problem (e.g. the library refuses it)
  bad?: boolean;
  title?: string;
  disabled?: boolean;
  className?: string;
}) {
  // (what is typed, null while it has no focus; also as a ref, for what
  // happens before the next render)
  const [typing, setTyping] = useState<string | null>(null);
  const typed = useRef<string | null>(null);
  const type = (text: string | null) => {
    typed.current = text;
    setTyping(text);
  };
  // (the value as it took the focus)
  const before = useRef<number | undefined>(undefined);
  // (what was left and is not valid, with the value then: shown until the
  // value changes, e.g. by its slider)
  const [refused, setRefused] = useState<{ text: string; value: number | undefined } | null>(null);
  const wrong = refused !== null && refused.value === value ? refused.text : null;
  const isRefused = (text: string) => text !== '' && !valid(Number(text));
  const set = (next: number | undefined) => {
    if (next === undefined) onClear?.();
    else if (next !== value) onChange(next);
  };
  const take = (text: string) => {
    if (text === '' && onClear) onClear();
    else if (text === '' || isRefused(text)) set(before.current);
    else set(Number(text));
  };
  const whole = value === undefined ? '' : String(value);
  const short = value === undefined ? '' : fitted(value, chars);
  const input = useRef<HTMLInputElement>(null);
  const why = wrong === null ? null : Number.isFinite(Number(wrong)) ? `It can be ${allowed}` : 'Not a number';
  useRefusal(label, why === null ? null : `“${wrong}” · ${why}`, input);
  return (
    <input
      ref={input}
      className={['sh-num', className].filter(Boolean).join(' ')}
      aria-label={label}
      inputMode="decimal"
      value={typing ?? wrong ?? short}
      placeholder={placeholder}
      disabled={disabled}
      data-bad={bad || (typing === null && wrong !== null) || undefined}
      data-long={(typing !== null && typing.length > chars) || undefined}
      title={why ?? (title ?? (Number(short) === value ? undefined : whole))}
      onFocus={(event) => {
        before.current = value;
        flushSync(() => type(wrong ?? whole));
        event.currentTarget.select();
      }}
      onChange={(event) => {
        type(event.target.value);
        if (!settled) take(event.target.value.trim());
      }}
      onBlur={() => {
        const text = typed.current?.trim();
        type(null);
        if (text !== undefined) {
          if (settled) take(text);
          setRefused(isRefused(text) ? { text, value: before.current } : null);
        }
        onDone?.();
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          type(null);
          setRefused(null);
          if (!settled) set(before.current);
        }
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      }}
    />
  );
}

// What makes an element (e.g. the label of a number) drag a value
// sideways: the span across 200 pixels, rounded (see snap)
// (a click without a drag stays a click, e.g. of the row it is in; a drag
// is no click)
export function useScrub(value: number | undefined, span: [number, number], onChange: (value: number) => void) {
  const start = useRef<{ x: number; v: number } | null>(null);
  const dragged = useRef(false);
  return {
    className: 'sh-scrub',
    title: 'Drag sideways to change it',
    onPointerDown: (event: React.PointerEvent<HTMLElement>) => {
      start.current = { x: event.clientX, v: value ?? 0 };
      dragged.current = false;
      event.currentTarget.setPointerCapture(event.pointerId);
      event.preventDefault();
    },
    onPointerMove: (event: React.PointerEvent<HTMLElement>) => {
      const s = start.current;
      if (!s || !(event.buttons & 1)) return;
      if (!dragged.current && Math.abs(event.clientX - s.x) < 3) return;
      dragged.current = true;
      onChange(snap(s.v + ((event.clientX - s.x) / 200) * (span[1] - span[0]), span));
    },
    onPointerUp: () => {
      start.current = null;
    },
    onClick: (event: React.MouseEvent<HTMLElement>) => {
      if (dragged.current) event.stopPropagation();
    },
  };
}

// (the width of the knob of a track, whose centre goes from half of it to
// half of it before the end; see styles.css)
const KNOB = 12;

// The place of a fraction of a track along it (of the centre of its knob)
export function trackPlace(at: number): string {
  return `calc(${KNOB / 2}px + ${at} * (100% - ${KNOB}px))`;
}

// What makes an element of a track (or the track) drag along it: the
// fraction of the track under the pointer, as it moves; and what is done
// as it is let go
export function dragsAlong(onAt: (at: number) => void, onEnd?: () => void) {
  const move = (event: React.PointerEvent<HTMLElement>) => {
    const box = event.currentTarget.closest('.sh-track')!.getBoundingClientRect();
    onAt(Math.max(0, Math.min(1, (event.clientX - box.left - KNOB / 2) / (box.width - KNOB))));
  };
  return {
    onPointerDown: (event: React.PointerEvent<HTMLElement>) => {
      // (no text selected by the drag: a drag that starts on a selection
      // drags the text instead, and the browser cancels the slider's)
      event.preventDefault();
      event.stopPropagation();
      event.currentTarget.setPointerCapture(event.pointerId);
      // (a click on the track moves its knob there)
      if (event.currentTarget.matches('.sh-track')) move(event);
    },
    onPointerMove: (event: React.PointerEvent<HTMLElement>) => {
      if (event.currentTarget.hasPointerCapture(event.pointerId)) move(event);
    },
    onPointerUp: onEnd,
  };
}

// A track, its knob at a fraction of it; a drag or a click moves it (then
// let go: onEnd); what else is on it, under its knob
export function Track({ at, label, onAt, onEnd, children }: { at: number; label?: string; onAt: (at: number) => void; onEnd?: () => void; children?: ReactNode }) {
  return (
    <div className="sh-track" role="slider" aria-label={label} aria-valuenow={at} {...dragsAlong(onAt, onEnd)}>
      <div className="sh-fill" style={{ width: trackPlace(at) }} />
      {children}
      <div className="sh-knob" style={{ left: trackPlace(at) }} />
    </div>
  );
}

// A choice, in the box of a row: what is chosen (faint, e.g. of none),
// and a menu of the choices
export function ChoiceBox({ label, text, title, entries, width = 240, faint, bad, disabled }: { label: string; text: ReactNode; title?: string; entries: MenuEntry[]; width?: number; faint?: boolean; bad?: boolean; disabled?: boolean }) {
  return (
    <DropMenu
      label={label}
      width={width}
      entries={entries}
      target={
        <button type="button" className="sh-num gm-choice" data-faint={faint || undefined} data-bad={bad || undefined} disabled={disabled} title={title ?? (typeof text === 'string' ? text : undefined)}>
          <span>{text}</span>
        </button>
      }
    />
  );
}
