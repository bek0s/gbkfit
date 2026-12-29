// A parameter of a new run as a row of its list: its title and unit, its
// value (the start of a free one), its limits, over a line that shows where
// its value is between them, and whether the fit frees it, in the columns
// of the list. Nothing of it moves as it is freed or opened. An expression
// typed in the box of its value is what it then follows (its tie), shown in
// the place of them all.
//
// Opened, under them: its name in the files, a slider whose walls are its
// limits (dragged too), its prior, the numbers of its own that the fitter
// takes (see FreeOptions), what it is tied to, and what gives it its
// properties. A limit it is not given is that of its description, shown
// faint. What the library finds wrong with an option marks the box of that
// option (see Problems), which stays as typed.
//
// One of several values (e.g. one per ring) has the same row, whose boxes
// set all of them at once; opened, a table sets each (see ValuesTable), in
// place of the slider. One solved from the data (a flux scale) says so, and
// opened, its prior.
import type { ReactNode } from 'react';
import { limitPlace } from '@/entities/fit/limits';
import {
  isObject,
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  titleOf,
  typesOf,
  type Defs,
  type Options,
  type Path,
} from '@/entities/library/schema';
import {
  elementsOf,
  freeOption,
  limitedSpan,
  limitsOf,
  naturalSpan,
  priorFits,
  propertyOf,
  SEVERAL,
  withFreedom,
  withFreeOption,
  withValue,
  withValues,
  type Element,
  type Param,
  type Setting,
} from '@/entities/parameter/params';
import { PASTE_NOTE } from '@/entities/parameter/pasted';
import type { FreeOptions } from '@/features/options/fitterOptions';
import { ExpressionBox, placeIn, useSpan, valueIn } from '@/features/parameters/ParamRow';
import { PasteColumns, ValuesTable } from '@/features/parameters/ValuesTable';
import { readable, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { isValid } from '@/shared/lib/values';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { dragsAlong, Slider, trackPlace } from '@/shared/ui/field/Slider';
import { isOwnClick } from '@/shared/ui/hooks/clicks';
import { Chevron } from '@/shared/ui/icons/signs';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';

// The characters that the boxes of a row show, at most
const CHARS = { value: 7, limit: 7, option: 8 };

interface FitRowProps {
  // (solve: how the data give it, if they can: of a flux scale)
  // (step_scale: what a relative step of it is a fraction of)
  param: Param & { solve: Options | null; step_scale: number | null };
  setting: Setting;
  property: unknown;
  // The path of its property in the setup, of its problems
  path: Path;
  // The half-width of the field (arcsec), for the span of its slider
  field: number;
  // The radii of the rings that its values are of (null: not of rings)
  radii: number[] | null;
  takes: FreeOptions;
  defs: Defs | undefined;
  // What gives it its properties (null: nothing yet), and what takes the
  // fit's own out, with the words of what it then has (null: it has none)
  from: string | null;
  takeOut: { text: string; onClick: () => void } | null;
  open: boolean;
  onOpen: () => void;
  current: boolean;
  onFree: (free: boolean) => void;
  onSet: (property: unknown) => void;
  // What it can be tied to, by the groups of the list (once open); it tied
  // to an expression (null: to none)
  ties: { title: string; params: Param[] }[];
  onTie: (expression: string | null) => void;
  // Whether the first expression that it follows is being typed, and as
  // that starts and ends
  isTying: boolean;
  onTying: (isTying: boolean) => void;
  // A flux scale solved from the data, or given its own values
  onSolved: (solved: boolean) => void;
}

export function FitRow(props: FitRowProps) {
  const {
    param,
    setting,
    property,
    path,
    radii,
    open,
    onOpen,
    current,
    onFree,
    onSet,
    onTie,
    isTying,
    onTying,
  } = props;
  const free = setting.kind === 'free';
  const badValue = useProblemsAt(free ? [...path, 'value'] : path, true) === 'error';
  const name = param.title ?? param.name;
  const unit = unitText(param.unit);
  const several = param.size > 1;
  const row = (
    <div
      role="presentation"
      className="fit-param"
      data-open={open || undefined}
      data-current={current || undefined}
      data-line={several ? 0 : undefined}
      onClick={(event) => {
        if (!isOwnClick(event)) onOpen();
      }}
    >
      <div className="fit-param-title">
        <Chevron open={open} className="fit-param-chevron" />
        <b title={[param.desc, param.name].filter(Boolean).join('\n')}>
          {name}
          {unit && <i>{unit}</i>}
        </b>
        {free && <PriorMark {...props} />}
      </div>
      {setting.kind === 'tied' || isTying ? (
        <ExpressionBox
          // (its box takes the focus as it starts to be typed)
          key={String(isTying)}
          expression={setting.kind === 'tied' ? setting.expression : ''}
          label={`${name}: what it follows`}
          placeholder="e.g. 2 * disk_incl"
          autoFocus={isTying}
          bad={badValue}
          onText={onTie}
          onNumber={(value) => onSet(withValues(undefined, param, [value]))}
          onDone={() => isTying && onTying(false)}
        />
      ) : !('values' in setting) ? (
        <span
          className="fit-param-set"
          title={setting.kind === 'solved' ? SOLVED_NOTE : 'Set in the file'}
        >
          {settingText(setting)}
        </span>
      ) : (
        <>
          <NumberInput
            value={
              property !== undefined && setting.values.every((v) => v === setting.values[0])
                ? setting.values[0]
                : undefined
            }
            label={several ? `${name}: every value` : name}
            placeholder={
              setting.values.length > 1
                ? endsText(setting.values)
                : unsetText(param, property, badValue)
            }
            title={
              several
                ? `Sets all ${param.size} values at once: open the row for each\n${PASTE_NOTE}`
                : undefined
            }
            chars={CHARS.value}
            settled={several}
            invalid={badValue}
            onChange={(v) => onSet(withValues(property, param, [v]))}
            onText={onTie}
          />
          <LimitBox {...props} end="min" />
          <LimitBox {...props} end="max" />
          <FreeBox
            name={name}
            free={!free ? false : setting.held ? 'mixed' : true}
            onFree={onFree}
          />
          {free && <LimitLine {...props} values={setting.values} />}
        </>
      )}
      {open && (
        <div className="fit-param-more">
          <span className="fit-param-name" data-own-click title="Its name in the files">
            {param.name}
          </span>
          {!several && 'values' in setting && setting.values.length > 0 && (
            <LimitTrack {...props} value={setting.values[0]} free={free} />
          )}
          {several && 'values' in setting && <EachValue {...props} />}
          {'values' in setting && <FreeLines {...props} free={free} />}
          {setting.kind === 'solved' && <SolvePrior solve={setting.solve} defs={props.defs} />}
          {param.solve && setting.kind !== 'tied' && <Solved {...props} />}
          {setting.kind !== 'other' && <TiedTo {...props} />}
          <SetBy {...props} />
        </div>
      )}
    </div>
  );
  if (!several) return row;
  return (
    <PasteColumns
      size={param.size}
      radii={radii}
      onPaste={(column, pasted) => paste(props, COLUMNS[column], pasted)}
    >
      {row}
    </PasteColumns>
  );
}

// What the boxes of a line set, in their order
const COLUMNS = ['value', 'min', 'max'] as const;

// A column pasted (see PasteColumns): the values, or the limits of the
// free ones
function paste(
  { param, property, onSet }: FitRowProps,
  key: (typeof COLUMNS)[number],
  pasted: (number | undefined)[],
): string | null {
  const elements = elementsOf(property, param);
  if (elements === null) return null;
  if (
    key !== 'value' &&
    elements.some((element, i) => pasted[i] !== undefined && !isObject(element))
  )
    return `Some of them are fixed: they have no ${key}`;
  onSet(
    propertyOf(
      elements.map((element, i) => {
        const number = pasted[i];
        return number === undefined
          ? element
          : key === 'value'
            ? withValue(element, number)
            : { ...(element as Options), [key]: number };
      }),
    ),
  );
  return null;
}

// Each value of a parameter of several, its limits, and whether the fit
// frees it. A problem of the library is of an option of all of them: the
// boxes marked are those that it can be about.
function EachValue({ param, property, path, radii, onSet }: FitRowProps) {
  const elements = elementsOf(property, param);
  const badFixed = useProblemsAt(path, true) === 'error';
  const bad = {
    value: useProblemsAt([...path, 'value']) === 'error',
    min: useProblemsAt([...path, 'min']) === 'error',
    max: useProblemsAt([...path, 'max']) === 'error',
  };
  if (elements === null) return null;
  const set = (i: number, element: Element) => onSet(propertyOf(elements.with(i, element)));
  return (
    <ValuesTable
      size={param.size}
      radii={radii}
      cells={(i) => {
        const element = elements[i];
        const name = `${param.title ?? param.name} ${radii ? `at ${significant(radii[i], 4)}″` : i + 1}`;
        const value =
          property === undefined
            ? undefined
            : isObject(element)
              ? (numberOf(element.value) ?? undefined)
              : element;
        const wrong = isObject(element)
          ? bad.value && refused(param, element, 'value')
          : badFixed && !isValid(element, param);
        return (
          <>
            <NumberInput
              value={value}
              label={name}
              placeholder={unsetText(param, property, wrong)}
              chars={CHARS.value}
              settled
              invalid={wrong}
              onChange={(v) => set(i, withValue(element, v))}
            />
            {(['min', 'max'] as const).map((end) =>
              isObject(element) ? (
                <LimitInput
                  key={end}
                  param={param}
                  own={element[end]}
                  name={name}
                  end={end}
                  bad={bad[end] && refused(param, element, end)}
                  onChange={(v) => set(i, withFreeOption(element, end, v) as Element)}
                />
              ) : (
                <span key={end} />
              ),
            )}
            <FreeBox
              name={name}
              free={isObject(element)}
              onFree={(free) => onSet(withFreedom(property, param, free, i))}
            />
          </>
        );
      }}
    />
  );
}

// Whether a problem of an option of the free values can be about that of
// one of them: a value out of its limits, or none; a limit needed, or on
// the wrong side of the other
function refused(param: Param, element: Options, key: (typeof COLUMNS)[number]): boolean {
  const [min, max] = limitsOf(param, [numberOf(element.min), numberOf(element.max)]);
  const value = numberOf(element.value);
  if (key === 'value')
    return (
      value === null || !isValid(value, param) || value < (min ?? value) || value > (max ?? value)
    );
  return (key === 'min' ? min : max) === null || (min !== null && max !== null && min >= max);
}

// Whether the fit frees a parameter, or a value of it (some of them: mixed)
function FreeBox({
  name,
  free,
  onFree,
}: {
  name: string;
  free: boolean | 'mixed';
  onFree: (free: boolean) => void;
}) {
  return (
    <button
      type="button"
      className="fit-free"
      role="checkbox"
      aria-checked={free}
      aria-label={`${name}: free in the fit`}
      title={free === 'mixed' ? 'Free them all (F)' : 'Free or fix (F)'}
      onClick={() => onFree(free !== true)}
    >
      <svg viewBox="0 0 12 12" aria-hidden="true">
        <path d={free === 'mixed' ? 'M2.5 6h7' : 'M2.5 6.5 5 9l4.5-6'} />
      </svg>
    </button>
  );
}

// Several values in a box: the first and the last (e.g. along the rings)
function endsText(values: number[]): string {
  if (values.length === 0) return 'none';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((v) => v === first)
    ? readable(first, 4)
    : `${readable(first, 3)}…${readable(last, 3)}`;
}

// What a box says of a value that is not set: the default of its
// parameter, which the library does not take by itself, or none
function unsetText(param: Param, property: unknown, bad: boolean): string {
  return bad
    ? 'needed'
    : property === undefined && param.default !== null
      ? String(param.default)
      : 'none';
}

// What a setting gives a parameter, as text
export function settingText(setting: Setting): string {
  if (setting.kind === 'tied') return setting.expression;
  if (setting.kind === 'solved') return 'solved from the data';
  return 'values' in setting ? endsText(setting.values) : 'set in the file';
}

function numberOf(value: unknown): number | null {
  return typeof value === 'number' ? value : null;
}

// Its limits in the fit, those of its description where it has none
function limits({
  param,
  property,
}: Pick<FitRowProps, 'param' | 'property'>): [number | null, number | null] {
  return limitsOf(param, [
    numberOf(freeOption(property, 'min')),
    numberOf(freeOption(property, 'max')),
  ]);
}

// The min or the max of a free parameter (of several values: of all the
// free ones); the room of it, of a fixed one
function LimitBox({
  param,
  setting,
  property,
  path,
  end,
  onSet,
}: FitRowProps & { end: 'min' | 'max' }) {
  const bad = useProblemsAt([...path, end]) === 'error';
  if (setting.kind !== 'free') return <span />;
  return (
    <LimitInput
      param={param}
      own={freeOption(property, end)}
      name={param.title ?? param.name}
      end={end}
      bad={bad}
      onChange={(v) => onSet(withFreeOption(property, end, v))}
    />
  );
}

// Where the value is between its limits (of several: each)
function LimitLine({ param, property, values }: FitRowProps & { values: number[] }) {
  const [min, max] = limits({ param, property });
  return (
    <span className="fit-line">
      {min !== null &&
        max !== null &&
        max > min &&
        values.map((value, i) => (
          <i key={i} style={{ left: `${limitPlace([min, max], value)}%` }} />
        ))}
    </span>
  );
}

// A min or a max, typed, or cleared (then that of the description of its
// parameter, if any)
function LimitInput({
  param,
  own,
  name,
  end,
  bad,
  onChange,
}: {
  param: Param;
  own: unknown;
  name: string;
  end: 'min' | 'max';
  bad: boolean;
  onChange: (value: number | undefined) => void;
}) {
  const given = limitsOf(param, [null, null])[end === 'min' ? 0 : 1];
  return (
    <NumberInput
      className={`fit-${end}`}
      value={numberOf(own) ?? undefined}
      label={`${end === 'min' ? 'Min' : 'Max'} of ${name}`}
      placeholder={
        own === SEVERAL ? SEVERAL : given !== null ? String(given) : bad ? 'needed' : 'none'
      }
      title={
        own === undefined && !bad
          ? given !== null
            ? `The ${end} of its description: type another to change it`
            : `No ${end}: type one to set it`
          : undefined
      }
      chars={CHARS.limit}
      settled
      invalid={bad}
      onChange={onChange}
      onClear={() => own !== undefined && onChange(undefined)}
    />
  );
}

// Its slider: over a span about its limits, which are walls on it, the
// values between them coloured; the value stays between them as it is
// dragged, and they on their side of it (a fixed one: over its natural
// span, without walls)
function LimitTrack(props: FitRowProps & { value: number; free: boolean }) {
  const { param, property, field, value, free, path, onSet } = props;
  const [min, max] = free ? limits(props) : [null, null];
  const [least, most] = limitsOf(param, [null, null]);
  const bad = useProblemsAt([...path, 'value']) === 'error';
  // (found again as a limit is typed: not as its wall is dragged)
  const of = (limits: [number | null, number | null]) => (free ? limits.join() : 'fixed');
  const { span, keepFor } = useSpan(
    value,
    () => (free ? limitedSpan(param, value, [min, max], field) : naturalSpan(param, value, field)),
    of([min, max]),
  );
  const drag = (v: number) => {
    const kept = Math.min(Math.max(v, min ?? v), max ?? v);
    if (isValid(kept, param)) onSet(withValues(property, param, [kept]));
  };
  const dragWall = (end: 'min' | 'max', v: number) => {
    const valid = Math.min(Math.max(v, least ?? v), most ?? v);
    const limit = end === 'min' ? Math.min(valid, value) : Math.max(valid, value);
    keepFor(of(end === 'min' ? [limit, max] : [min, limit]));
    onSet(withFreeOption(property, end, limit));
  };
  return (
    <div className="fit-slide" data-free={free || undefined} data-bad={bad || undefined}>
      <Slider
        at={placeIn(span, value)}
        label={param.title ?? param.name}
        onAt={(at) => drag(valueIn(span, at))}
      >
        {free && (
          <div
            className="fit-zone"
            style={{
              left: min === null ? 0 : trackPlace(placeIn(span, min)),
              right: max === null ? 0 : trackPlace(1 - placeIn(span, max)),
            }}
          />
        )}
        {(
          [
            ['min', min],
            ['max', max],
          ] as const
        ).map(
          ([end, limit]) =>
            limit !== null && (
              <div
                key={end}
                className="fit-wall"
                title={`Drag the ${end}`}
                style={{ left: trackPlace(placeIn(span, limit)) }}
                {...dragsAlong((at) => dragWall(end, valueIn(span, at)))}
              />
            ),
        )}
      </Slider>
    </div>
  );
}

// The other options of a free parameter, a line each (greyed, of a fixed
// one): its prior, one of those that say something of it, and under it its
// numbers; and the numbers that the fitter takes
function FreeLines({
  param,
  property,
  path,
  takes,
  defs,
  free,
  onSet,
  setting,
}: FitRowProps & { free: boolean }) {
  const name = param.title ?? param.name;
  const prior = freeOption(property, 'prior');
  const setPrior = (next: Options | undefined) => onSet(withFreeOption(property, 'prior', next));
  const type = isObject(prior) ? String(prior.type) : null;
  const isBad = useProblemsAt([...path, 'prior'], true) === 'error';
  // (what a new prior starts from: about the value, or between the limits)
  const [min, max] = limits({ param, property });
  const value = 'values' in setting ? setting.values[0] : undefined;
  const known: Record<string, number | null | undefined> = { mean: value, min, max };
  const started = (next: string): Options => ({
    type: next,
    ...Object.fromEntries(
      numbersOf(defs, next)
        .filter((key) => known[key] != null)
        .map((key) => [key, known[key]]),
    ),
  });
  const NONE = takes.samples ? 'Uniform' : 'None';
  const none = {
    label: NONE,
    description: takes.samples ? 'From min to max' : undefined,
    current: prior === undefined,
    onClick: () => setPrior(undefined),
  };
  return (
    <div className="fit-param-more" data-off={!free || undefined}>
      <Line title="Prior" about={optionAbout(propertiesOf(defs?.FreeElement).prior, 'prior')}>
        <ChoiceBox
          label={`The prior of ${name}`}
          text={type !== null ? titleOf(defs, 'prior', type) : prior === SEVERAL ? SEVERAL : NONE}
          faint={prior === undefined}
          invalid={isBad}
          disabled={!free}
          entries={[
            none,
            ...typesOf(defs, 'prior')
              .filter(
                (choice) =>
                  choice.value === type ||
                  (numbersOf(defs, choice.value).length > 0 && priorFits(choice.value, param)),
              )
              .map((choice) => ({
                label: choice.label,
                description: choice.description,
                current: choice.value === type,
                onClick: () => choice.value !== type && setPrior(started(choice.value)),
              })),
          ]}
        />
      </Line>
      {isObject(prior) &&
        type !== null &&
        numbersOf(defs, type).map((key) => {
          const node = propertiesOf(memberOf(defs, 'prior', type))[key];
          return (
            <OwnNumber
              key={key}
              path={[...path, 'prior', key]}
              title={optionTitle(node, key)}
              about={optionAbout(node, key)}
              unset={typeof node?.default === 'number' ? String(node.default) : 'needed'}
              label={`${name}: ${key} of its prior`}
              value={prior[key]}
              disabled={!free}
              isInner
              onChange={(v) =>
                setPrior(v === undefined ? without(prior, key) : { ...prior, [key]: v })
              }
            />
          );
        })}
      {takes.numbers.map(({ key, title, about, given, unset }) => (
        <OwnNumber
          key={key}
          path={[...path, key]}
          title={title}
          about={given === null && unset ? `${about}\nWithout one: ${unset}` : about}
          unset={given === null ? 'auto' : String(given)}
          label={`${title}: ${name}`}
          value={freeOption(property, key)}
          disabled={!free}
          onChange={(v) => onSet(withFreeOption(property, key, v))}
        >
          {key === 'step' && stepText(freeOption(property, key) ?? given, param)}
        </OwnNumber>
      ))}
    </div>
  );
}

// A line of what opens from a row: what it is (one of the option over it,
// indented: isInner), and what it holds, in the columns of the value and
// its limits
function Line({
  title,
  about,
  isInner = false,
  children,
}: {
  title: string;
  about?: string;
  isInner?: boolean;
  children: ReactNode;
}) {
  return (
    <>
      <span className="fit-param-label" data-inner={isInner || undefined} title={about}>
        {title}
      </span>
      <div className="fit-param-held">{children}</div>
    </>
  );
}

// A step of the differences, a fraction, in the unit of its parameter
function stepText(step: unknown, { step_scale, unit }: FitRowProps['param']): string | null {
  return typeof step === 'number' && step_scale !== null
    ? `= ${significant(step * step_scale, 3)}${unitText(unit) ? ` ${unitText(unit)}` : ''}`
    : null;
}

// The options of a type of prior, if each is a number (none: it is set in
// the file, e.g. a distribution of SciPy)
function numbersOf(defs: Defs | undefined, type: string): string[] {
  const { type: _, ...options } = propertiesOf(memberOf(defs, 'prior', type));
  return Object.values(options).every((node) => node.type === 'number') ? Object.keys(options) : [];
}

function without(options: Options, key: string): Options {
  const { [key]: _, ...rest } = options;
  return rest;
}

// A number of a free parameter (of its prior, or one that the fitter
// takes), and what it comes to
function OwnNumber({
  path,
  title,
  about,
  unset,
  label,
  value,
  disabled,
  isInner,
  onChange,
  children,
}: {
  path: Path;
  title: string;
  about?: string;
  unset: string;
  label: string;
  value: unknown;
  disabled: boolean;
  isInner?: boolean;
  onChange: (value: number | undefined) => void;
  children?: ReactNode;
}) {
  const bad = useProblemsAt(path) === 'error';
  return (
    <Line title={title} about={about} isInner={isInner}>
      <NumberInput
        value={numberOf(value) ?? undefined}
        label={label}
        placeholder={value === SEVERAL ? SEVERAL : bad ? 'needed' : unset}
        chars={CHARS.option}
        settled
        invalid={bad}
        disabled={disabled}
        onChange={onChange}
        onClear={() => value !== undefined && onChange(undefined)}
      />
      {children && <span>{children}</span>}
    </Line>
  );
}

// What solved values are, to a fit
const SOLVED_NOTE =
  'Solved: each value comes from the data, by exact formulas at every step of the fit; not a free parameter';

// The prior of solved values, as the file has it
function SolvePrior({ solve, defs }: { solve: Options; defs: Defs | undefined }) {
  const { type, ...options } = solve;
  return (
    <Line title="Prior">
      <span>{priorText(titleOf(defs, 'solve', String(type)), options)}</span>
    </Line>
  );
}

// Whether a flux scale is solved from the data, or has values of its own
function Solved({ param, setting, onSolved }: FitRowProps) {
  const solved = setting.kind === 'solved';
  const [data, own] = ['From the data', 'No'];
  return (
    <Line title="Solved" about={SOLVED_NOTE}>
      <ChoiceBox
        label={`Whether ${param.title ?? param.name} is solved`}
        text={solved ? data : own}
        faint={!solved}
        entries={[
          { label: data, current: solved, onClick: () => solved || onSolved(true) },
          { label: own, current: !solved, onClick: () => solved && onSolved(false) },
        ]}
      />
    </Line>
  );
}

// What it is tied to: another parameter, chosen by the titles of the list,
// or an expression, typed in the box of its value
function TiedTo({ param, setting, ties, onTie, onTying }: FitRowProps) {
  const tied = setting.kind === 'tied' ? setting.expression.trim() : null;
  const none = 'None: its own value';
  const titled = (p: Param) => p.title ?? p.name;
  const group = ties.find(({ params }) => params.some((p) => p.name === tied));
  const other = group?.params.find((p) => p.name === tied);
  return (
    <Line
      title="Tied to"
      about="It takes the value of another parameter, or of an expression, as the fit changes it"
    >
      <ChoiceBox
        label={`What ${titled(param)} is tied to`}
        text={group && other ? `${titled(other)}, ${group.title}` : (tied ?? none)}
        faint={tied === null}
        returnFocus={false}
        entries={[
          { label: none, current: tied === null, onClick: () => onTie(null) },
          ...ties.flatMap(({ title, params }) =>
            params.map((p) => ({
              label: `${titled(p)}, ${title}`,
              description: p.name,
              current: p.name === tied,
              onClick: () => onTie(p.name),
            })),
          ),
          {
            label: 'An expression…',
            current: tied !== null && !other,
            onClick: () => onTying(true),
          },
        ]}
      />
    </Line>
  );
}

// What gives it its properties; the fit's own can go back to what it had
function SetBy({ from, takeOut }: FitRowProps) {
  return (
    <Line title="Set by">
      <span>{from ?? 'nothing yet'}</span>
      {takeOut && (
        <button type="button" className="fit-param-out" onClick={takeOut.onClick}>
          {takeOut.text}
        </button>
      )}
    </Line>
  );
}

// A prior as text: its title and its options (e.g. 'Gaussian, mean 1')
export function priorText(title: string, options: Options): string {
  return [title, ...Object.entries(options).map(([key, v]) => `${key} ${v}`)].join(', ');
}

// The mark of a prior, after its title: a small curve, which says it
function PriorMark({ property, path, defs }: FitRowProps) {
  const bad = useProblemsAt([...path, 'prior']) === 'error';
  const prior = freeOption(property, 'prior');
  if (prior === undefined) return null;
  const { type, ...options }: Options = isObject(prior) ? prior : {};
  const text =
    type === undefined
      ? 'Several priors'
      : `Prior: ${priorText(titleOf(defs, 'prior', String(type)), options)}`;
  return (
    <svg
      className="fit-prior"
      data-bad={bad || undefined}
      viewBox="0 0 13 10"
      role="img"
      aria-label={text}
    >
      <title>{text}</title>
      <path d="M1 9c3 0 3-8 5.5-8S9 9 12 9" />
    </svg>
  );
}
