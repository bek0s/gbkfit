// The rows of the sheets of the screens, on one grid for all of them, so
// that every value starts at one edge: what a row is (its title and unit,
// and a note under it), and its value in a box; and what the rows hold:
// numbers, typed or dragged, tracks, choices, texts and lists of numbers.
import { useRef, useState, type HTMLAttributes, type ReactNode, type Ref } from 'react';
import { flushSync } from 'react-dom';
import { fitted, significant } from '@/shared/lib/format';
import { snap } from '@/shared/lib/values';
import { Caret } from '../button/buttons';
import { DropMenu, type MenuEntry } from '../overlay/overlays';
import { useRefusal } from './refused';

// A row: what it is (its title, its unit after it, or a menu of its units,
// and a line under it), its box, and what is beside the box (e.g. a
// slider, a pill); what it holds across the row under them. A box of a
// number is as wide as a number; any other takes the room that what is
// beside it leaves. One that opens (onOpen; a chevron before its title
// says so) is opened by a click on it, but on what it holds that takes a
// click (its box, its slider). A row that is a block of its sheet by
// itself (heading) has the title of one.
export function Row({
  title,
  titleProps,
  unit,
  sub,
  box,
  beside,
  heading,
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
  unit?: ReactNode;
  sub?: ReactNode;
  box?: ReactNode;
  beside?: ReactNode;
  heading?: boolean;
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
      role="presentation"
      {...rest}
      ref={ref}
      className={['sh-row', onOpen && 'sh-opens', className].filter(Boolean).join(' ')}
      data-heading={heading || undefined}
      data-open={open || undefined}
      data-current={current || undefined}
      onClick={
        onOpen &&
        ((event) => {
          if (!(event.target as HTMLElement).closest('input, button, textarea, .sh-track'))
            onOpen();
        })
      }
    >
      {onOpen && (
        <button
          type="button"
          className="sh-unfold"
          aria-expanded={open ?? false}
          aria-label={open ? 'Fold' : 'Unfold'}
          onClick={onOpen}
        >
          <svg className="sh-chev" viewBox="0 0 16 16" aria-hidden="true">
            <path d="M6 4l4 4-4 4" />
          </svg>
        </button>
      )}
      <div className="sh-title">
        <b {...titleProps}>
          {title}
          {unit && <i>{unit}</i>}
        </b>
        {sub && <small>{sub}</small>}
      </div>
      <div className="sh-control">
        {box}
        {beside}
      </div>
      {children}
    </div>
  );
}

// A row that is only read: what it is, and its value as text, from the edge
// of the boxes
export function Fact({
  title,
  about,
  children,
}: {
  title: string;
  about?: string;
  children: ReactNode;
}) {
  return (
    <Row
      className="sh-fact"
      title={title}
      titleProps={{ title: about }}
      box={<span>{children}</span>}
    />
  );
}

// The characters a number box shows of its value, at most (see fitted)
const BOX_CHARS = 8;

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
// kept whole, and says so in its tooltip). A box that takes a text too
// (an expression that the value follows) gives it as it is left.
export function NumberInput({
  value,
  label,
  onChange,
  onClear,
  onText,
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
  // (what is left that is no number, if the box takes it)
  onText?: (text: string) => void;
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
  // (not e.g. a minus alone, on the way to a number)
  const isText = (text: string) =>
    onText !== undefined && !/^[-+.]*$/.test(text) && Number.isNaN(Number(text));
  const isRefused = (text: string) => text !== '' && !isText(text) && !valid(Number(text));
  const set = (next: number | undefined) => {
    if (next === undefined) onClear?.();
    else if (next !== value) onChange(next);
  };
  const take = (text: string) => {
    if (text === '' && onClear) onClear();
    else if (text === '' || isText(text) || isRefused(text)) set(before.current);
    else set(Number(text));
  };
  const whole = value === undefined ? '' : String(value);
  const short = value === undefined ? '' : fitted(value, chars);
  const input = useRef<HTMLInputElement>(null);
  const why =
    wrong === null
      ? null
      : Number.isFinite(Number(wrong))
        ? `It can be ${allowed}`
        : 'Not a number';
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
      data-text={(typing !== null && isText(typing.trim())) || undefined}
      title={
        why ?? title ?? (Number(short) !== value ? whole : onText && 'A number, or an expression')
      }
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
          if (isText(text)) onText?.(text);
          else if (settled) take(text);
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
export function useScrub(
  value: number | undefined,
  span: [number, number],
  onChange: (value: number) => void,
) {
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
// fraction of the track under the pointer, as it moves
export function dragsAlong(onAt: (at: number) => void) {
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
  };
}

// The way each arrow key moves the knob of a track
const ARROWS: Record<string, number> = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 };

// A track, its knob at a fraction of it; a drag or a click moves it, and of
// one with a step (a fraction), the arrow keys too; what else is on it,
// under its knob
export function Track({
  at,
  label,
  step,
  onAt,
  children,
}: {
  at: number;
  label?: string;
  step?: number;
  onAt: (at: number) => void;
  children?: ReactNode;
}) {
  return (
    <div
      className="sh-track"
      role="slider"
      aria-label={label}
      aria-valuenow={at}
      tabIndex={step === undefined ? undefined : 0}
      onKeyDown={(event) => {
        const by = ARROWS[event.key];
        if (step === undefined || by === undefined) return;
        event.preventDefault();
        onAt(Math.max(0, Math.min(1, at + by * step)));
      }}
      {...dragsAlong(onAt)}
    >
      <div className="sh-fill" style={{ width: trackPlace(at) }} />
      {children}
      <div className="sh-knob" style={{ left: trackPlace(at) }} />
    </div>
  );
}

// The width of a menu that says what its choices are (px)
const DESCRIBED = 300;

// A choice, in the box of a row: what is chosen (faint, e.g. of none),
// and a menu of the choices: as wide as they are, or as the box, unless
// it says what they are
export function ChoiceBox({
  label,
  text,
  title,
  entries,
  width,
  search,
  faint,
  bad,
  disabled,
  returnFocus,
}: {
  label: string;
  text: ReactNode;
  title?: string;
  entries: MenuEntry[];
  width?: number;
  search?: boolean;
  faint?: boolean;
  bad?: boolean;
  disabled?: boolean;
  returnFocus?: boolean;
}) {
  return (
    <DropMenu
      label={label}
      width={
        width ??
        (entries.some((entry) => 'description' in entry && entry.description)
          ? DESCRIBED
          : undefined)
      }
      search={search}
      returnFocus={returnFocus}
      entries={entries}
      target={
        <button
          type="button"
          className="sh-num sh-choice"
          data-faint={faint || undefined}
          data-bad={bad || undefined}
          disabled={disabled}
          title={title ?? (typeof text === 'string' ? text : undefined)}
        >
          <span>{text}</span>
          <Caret />
        </button>
      }
    />
  );
}

// A list of numbers as typed (e.g. '2 × 2 × 1'): a click selects it, to
// type another over it; set as it is typed once each of its numbers is
// valid; none, what no numbers read as
export function ListInput({
  value,
  label,
  none = 'none',
  valid,
  onChange,
}: {
  value: unknown;
  label: string;
  none?: string;
  valid: (value: number) => boolean;
  onChange: (value: unknown) => void;
}) {
  const [typing, setTyping] = useState<string | null>(null);
  return (
    <input
      className="sh-num sh-text"
      aria-label={label}
      value={typing ?? listText(value)}
      placeholder={none}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => {
        setTyping(event.target.value);
        const text = event.target.value.trim();
        if (text === '') return onChange(undefined);
        const parts = text
          .split(/\s*(?:[×x*,]|\s)\s*/i)
          .filter(Boolean)
          .map(Number);
        if (parts.length === 0 || !parts.every(valid)) return;
        onChange(parts);
      }}
      onBlur={() => setTyping(null)}
      onKeyDown={(event) => event.key === 'Enter' && event.currentTarget.blur()}
    />
  );
}

// A list of numbers as written, apart by commas (one: the number)
function listText(value: unknown): string {
  const show = (v: unknown) => (typeof v === 'number' ? significant(v, 6) : '?');
  if (Array.isArray(value)) return value.map(show).join(', ');
  return value === undefined || value === null ? '' : show(value);
}

// A text, as typed: set as it is left (or entered)
export function TextBox({
  value,
  label,
  placeholder,
  narrow = false,
  onChange,
}: {
  value: string;
  label: string;
  placeholder: string;
  narrow?: boolean;
  onChange: (text: string) => void;
}) {
  const [typing, setTyping] = useState<string | null>(null);
  return (
    <input
      className={narrow ? 'sh-num sh-text ob-unit-box' : 'sh-num sh-text'}
      aria-label={label}
      value={typing ?? value}
      placeholder={placeholder}
      spellCheck={false}
      onChange={(event) => setTyping(event.target.value)}
      onBlur={() => {
        if (typing !== null && typing.trim() !== value) onChange(typing.trim());
        setTyping(null);
      }}
      onKeyDown={(event) => event.key === 'Enter' && event.currentTarget.blur()}
    />
  );
}
