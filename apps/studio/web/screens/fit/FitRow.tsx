// A parameter of a fit as a row of its list: its title and unit, its value
// (the start of a free one), its limits, and whether the fit frees it, in
// the columns of the list. Nothing of it moves as it is freed or opened.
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
// place of the slider. A tie shows its expression; one solved from the
// data (a flux scale) says so, and opened, its prior.
import type { ReactNode } from 'react';
import { elementsOf, freeOption, limitedSpan, limitsOf, naturalSpan, propertyOf, SEVERAL, withFreedom, withFreeOption, withValue, withValues, type Element, type Param, type Setting } from '../../components/params';
import { placeIn, TieBox, TitleOf, useSpan, valueIn } from '../../components/ParamRow';
import { useProblemsAt } from '../../components/Problems';
import { significant } from '../../components/format';
import { isObject, memberOf, optionAbout, optionTitle, propertiesOf, titleOf, typesOf, type Defs, type Options, type Path } from '../../components/schema';
import { ChoiceBox, dragsAlong, NumberInput, Track, trackPlace } from '../../components/ui/rows';
import { unitText } from '../../components/units';
import { isValid } from '../../components/values';
import { PasteColumns, ValuesTable } from '../../components/ValuesTable';
import { PASTE_NOTE } from '../../components/pasted';
import type { FreeOptions } from './fitter';

// The characters that the boxes of a row show, at most
const CHARS = { value: 8, limit: 7, option: 8 };

export interface FitRowProps {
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
  // What gives it its properties (null: its default), and what takes the
  // fit's own out (null: it has none)
  from: string | null;
  onTakeOut: (() => void) | null;
  open: boolean;
  onOpen: () => void;
  current: boolean;
  onFree: (free: boolean) => void;
  onSet: (property: unknown) => void;
  // (as a slider is dragged, and as it is let go)
  onMove: (property: unknown) => void;
  onMoved: () => void;
  // What it can be tied to, by the groups of the list (once open); it tied
  // to an expression (null: to none)
  ties: { title: string; params: Param[] }[];
  onTie: (expression: string | null) => void;
  // Whether its tie is being typed, and as it has been (null: left)
  tying: boolean;
  onTied: (expression: string | null) => void;
  // A flux scale solved from the data, or given its own values
  onSolved: (solved: boolean) => void;
}

export function FitRow(props: FitRowProps) {
  const { param, setting, property, path, radii, open, onOpen, current, onFree, onSet, tying, onTied } = props;
  const free = setting.kind === 'free';
  const badValue = useProblemsAt(free ? [...path, 'value'] : path, true) === 'error';
  const name = param.title ?? param.name;
  const several = param.size > 1;
  const row = (
    <div
      className="sh-row sh-opens fp-row"
      data-open={open || undefined}
      data-current={current || undefined}
      data-line={several ? 0 : undefined}
      onClick={(event) => {
        if (!(event.target as HTMLElement).closest('input, button, .sh-track, .fp-name, .vt')) onOpen();
      }}
    >
      <div className="sh-title">
        <b title={[name, param.desc].filter(Boolean).join('\n')}>
          <TitleOf title={name} unit={param.unit} />
        </b>
        {free && <PriorMark {...props} />}
      </div>
      {tying ? (
        <TieBox expression={setting.kind === 'tied' ? setting.expression : ''} onDone={onTied} />
      ) : !('values' in setting) ? (
        <span className="sh-num ob-ro fx-ro fp-tie" title={{ tied: 'Tied: its value follows the expression', solved: SOLVED_NOTE, other: 'Set in the file' }[setting.kind]}>
          {settingText(setting)}
        </span>
      ) : (
        <>
          <NumberInput
            className="fp-value"
            value={property !== undefined && setting.values.every((v) => v === setting.values[0]) ? setting.values[0] : undefined}
            label={several ? `${name}: every value` : name}
            placeholder={setting.values.length > 1 ? endsText(setting.values) : unsetText(param, property, badValue)}
            title={several ? `Sets all ${param.size} values at once: open the row for each\n${PASTE_NOTE}` : undefined}
            chars={CHARS.value}
            settled={several}
            bad={badValue}
            onChange={(v) => onSet(withValues(property, param, [v]))}
          />
          <LimitBox {...props} end="min" />
          <LimitBox {...props} end="max" />
          <FreeBox name={name} free={!free ? false : setting.held ? 'mixed' : true} onFree={onFree} />
        </>
      )}
      {open && (
        <div className="fp-more">
          <span className="fp-name" title="Its name in the files">
            {param.name}
          </span>
          {!several && 'values' in setting && setting.values.length > 0 && <LimitTrack {...props} value={setting.values[0]} free={free} />}
          {several && 'values' in setting && <EachValue {...props} />}
          {'values' in setting && <FreeLines {...props} free={free} />}
          {setting.kind === 'solved' && <SolvePrior solve={setting.solve} defs={props.defs} />}
          {param.solve && setting.kind !== 'tied' && <Solved {...props} />}
          {setting.kind !== 'other' && <TiedTo {...props} />}
          <From {...props} />
        </div>
      )}
    </div>
  );
  if (!several) return row;
  return (
    <PasteColumns size={param.size} radii={radii} onPaste={(column, pasted) => paste(props, COLUMNS[column], pasted)}>
      {row}
    </PasteColumns>
  );
}

// What the boxes of a line set, in their order
const COLUMNS = ['value', 'min', 'max'] as const;

// A column pasted (see PasteColumns): the values, or the limits of the
// free ones
function paste({ param, property, onSet }: FitRowProps, key: (typeof COLUMNS)[number], pasted: (number | undefined)[]): string | null {
  const elements = elementsOf(property, param);
  if (elements === null) return null;
  if (key !== 'value' && elements.some((element, i) => pasted[i] !== undefined && !isObject(element))) return `Some of them are fixed: they have no ${key}`;
  onSet(
    propertyOf(
      elements.map((element, i) => {
        const number = pasted[i];
        return number === undefined ? element : key === 'value' ? withValue(element, number) : { ...(element as Options), [key]: number };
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
  const bad = { value: useProblemsAt([...path, 'value']) === 'error', min: useProblemsAt([...path, 'min']) === 'error', max: useProblemsAt([...path, 'max']) === 'error' };
  if (elements === null) return null;
  const set = (i: number, element: Element) => onSet(propertyOf(elements.with(i, element)));
  return (
    <ValuesTable
      size={param.size}
      radii={radii}
      cells={(i) => {
        const element = elements[i];
        const name = `${param.title ?? param.name} ${radii ? `at ${significant(radii[i], 4)}″` : i + 1}`;
        const value = property === undefined ? undefined : isObject(element) ? (numberOf(element.value) ?? undefined) : element;
        const wrong = isObject(element) ? (bad.value && refused(param, element, 'value')) : badFixed && !isValid(element, param);
        return (
          <>
            <NumberInput value={value} label={name} placeholder={unsetText(param, property, wrong)} chars={CHARS.value} settled bad={wrong} onChange={(v) => set(i, withValue(element, v))} />
            {(['min', 'max'] as const).map((end) =>
              isObject(element) ? (
                <LimitInput key={end} param={param} own={element[end]} name={name} end={end} bad={bad[end] && refused(param, element, end)} onChange={(v) => set(i, withFreeOption(element, end, v) as Element)} />
              ) : (
                <span key={end} />
              ),
            )}
            <FreeBox name={name} free={isObject(element)} onFree={(free) => onSet(withFreedom(property, param, free, i))} />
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
  if (key === 'value') return value === null || !isValid(value, param) || value < (min ?? value) || value > (max ?? value);
  return (key === 'min' ? min : max) === null || (min !== null && max !== null && min >= max);
}

// Whether the fit frees a parameter, or a value of it (some of them: mixed)
function FreeBox({ name, free, onFree }: { name: string; free: boolean | 'mixed'; onFree: (free: boolean) => void }) {
  const title = free === 'mixed' ? 'Some are free: click to free them all' : free ? 'Free: click to fix it at its value' : 'Fixed: click to free it';
  return (
    <button type="button" className="fp-free" role="checkbox" aria-checked={free} aria-label={`${name}: free in the fit`} title={title} onClick={() => onFree(free !== true)}>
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
  return values.every((v) => v === first) ? significant(first, 4) : `${significant(first, 3)}…${significant(last, 3)}`;
}

// What a box says of a value that is not set: the default of its
// parameter, which the library does not take by itself, or none
function unsetText(param: Param, property: unknown, bad: boolean): string {
  return bad ? 'needed' : property === undefined && param.default !== null ? String(param.default) : 'none';
}

// What a setting gives a parameter, as text
export function settingText(setting: Setting): string {
  if (setting.kind === 'tied') return `= ${setting.expression}`;
  if (setting.kind === 'solved') return 'solved from the data';
  return 'values' in setting ? endsText(setting.values) : 'set in the file';
}

function numberOf(value: unknown): number | null {
  return typeof value === 'number' ? value : null;
}

// Its limits in the fit, those of its description where it has none
function limits({ param, property }: Pick<FitRowProps, 'param' | 'property'>): [number | null, number | null] {
  return limitsOf(param, [numberOf(freeOption(property, 'min')), numberOf(freeOption(property, 'max'))]);
}

// The min or the max of a free parameter (of several values: of all the
// free ones); the room of it, of a fixed one
function LimitBox({ param, setting, property, path, end, onSet }: FitRowProps & { end: 'min' | 'max' }) {
  const bad = useProblemsAt([...path, end]) === 'error';
  if (setting.kind !== 'free') return <span />;
  return <LimitInput param={param} own={freeOption(property, end)} name={param.title ?? param.name} end={end} bad={bad} onChange={(v) => onSet(withFreeOption(property, end, v))} />;
}

// A min or a max, typed, or cleared (then that of the description of its
// parameter, if any)
function LimitInput({ param, own, name, end, bad, onChange }: { param: Param; own: unknown; name: string; end: 'min' | 'max'; bad: boolean; onChange: (value: number | undefined) => void }) {
  const given = limitsOf(param, [null, null])[end === 'min' ? 0 : 1];
  return (
    <NumberInput
      className="fp-limit"
      value={numberOf(own) ?? undefined}
      label={`${end === 'min' ? 'Min' : 'Max'} of ${name}`}
      placeholder={own === SEVERAL ? SEVERAL : given !== null ? String(given) : bad ? 'needed' : 'none'}
      title={own === undefined && !bad ? (given !== null ? `The ${end} of its description: type another to change it` : `No ${end}: type one to set it`) : undefined}
      chars={CHARS.limit}
      settled
      bad={bad}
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
  const { param, property, field, value, free, path, onMove, onMoved } = props;
  const [min, max] = free ? limits(props) : [null, null];
  const [least, most] = limitsOf(param, [null, null]);
  const bad = useProblemsAt([...path, 'value']) === 'error';
  // (found again as a limit is typed: not as its wall is dragged)
  const of = (limits: [number | null, number | null]) => (free ? limits.join() : 'fixed');
  const { span, keepFor } = useSpan(value, () => (free ? limitedSpan(param, value, [min, max], field) : naturalSpan(param, value, field)), of([min, max]));
  const drag = (v: number) => {
    const kept = Math.min(Math.max(v, min ?? v), max ?? v);
    if (isValid(kept, param)) onMove(withValues(property, param, [kept]));
  };
  const dragWall = (end: 'min' | 'max', v: number) => {
    const valid = Math.min(Math.max(v, least ?? v), most ?? v);
    const limit = end === 'min' ? Math.min(valid, value) : Math.max(valid, value);
    keepFor(of(end === 'min' ? [limit, max] : [min, limit]));
    onMove(withFreeOption(property, end, limit));
  };
  return (
    <div className="fp-slide" data-free={free || undefined} data-bad={bad || undefined}>
      <Track at={placeIn(span, value)} label={param.title ?? param.name} onAt={(at) => drag(valueIn(span, at))} onEnd={onMoved}>
        {free && <div className="fp-zone" style={{ left: min === null ? 0 : trackPlace(placeIn(span, min)), right: max === null ? 0 : trackPlace(1 - placeIn(span, max)) }} />}
        {([['min', min], ['max', max]] as const).map(([end, limit]) => limit !== null && <div key={end} className="fp-wall" title={`Drag the ${end}`} style={{ left: trackPlace(placeIn(span, limit)) }} {...dragsAlong((at) => dragWall(end, valueIn(span, at)), onMoved)} />)}
      </Track>
    </div>
  );
}

// The other options of a free parameter, a line each (greyed, of a fixed
// one): its prior, and the numbers that the fitter takes
function FreeLines({ param, property, path, takes, defs, free, onSet, setting }: FitRowProps & { free: boolean }) {
  const name = param.title ?? param.name;
  const prior = freeOption(property, 'prior');
  const setPrior = (next: Options | undefined) => onSet(withFreeOption(property, 'prior', next));
  const none = takes.samples ? 'none: uniform from min to max' : 'none';
  const type = isObject(prior) ? String(prior.type) : null;
  // (what a new prior starts from: about the value, or between the limits)
  const [min, max] = limits({ param, property });
  const value = 'values' in setting ? setting.values[0] : undefined;
  const known: Record<string, number | null | undefined> = { mean: value, min, max };
  const started = (next: string): Options => ({ type: next, ...Object.fromEntries(numbersOf(defs, next).filter((key) => known[key] != null).map((key) => [key, known[key]])) });
  return (
    <div className="fp-options" data-off={!free || undefined}>
      <span className="fp-label" title={optionAbout(propertiesOf(defs?.FreeElement).prior, 'prior')}>
        Prior
      </span>
      <div className="fp-wide">
        <PriorBox
          path={path}
          label={`The prior of ${name}`}
          text={type !== null ? titleOf(defs, 'prior', type) : prior === SEVERAL ? SEVERAL : none}
          none={prior === undefined}
          disabled={!free}
          entries={[
            { label: none, current: prior === undefined, onClick: () => setPrior(undefined) },
            ...typesOf(defs, 'prior')
              .filter((choice) => numbersOf(defs, choice.value).length > 0)
              .map((choice) => ({ label: choice.label, description: choice.description, current: choice.value === type, onClick: () => choice.value !== type && setPrior(started(choice.value)) })),
          ]}
        />
      </div>
      {isObject(prior) && type !== null && (
        <div className="fp-wide fp-numbers">
          {numbersOf(defs, type).map((key) => (
            <PriorNumber key={key} path={[...path, 'prior', key]} node={propertiesOf(memberOf(defs, 'prior', type))[key]} name={key} value={prior[key]} label={`${name}: ${key} of its prior`} onChange={(v) => setPrior(v === undefined ? without(prior, key) : { ...prior, [key]: v })} />
          ))}
        </div>
      )}
      {takes.numbers.map(({ key, title, about, given, unset }) => (
        <OwnNumber key={key} path={[...path, key]} title={title} about={given === null && unset ? `${about}\nWithout one: ${unset}` : about} given={given} label={`${title}: ${name}`} value={freeOption(property, key)} disabled={!free} onChange={(v) => onSet(withFreeOption(property, key, v))}>
          {key === 'step' && stepText(freeOption(property, key) ?? given, param)}
        </OwnNumber>
      ))}
    </div>
  );
}

// A step of the differences, a fraction, in the unit of its parameter
function stepText(step: unknown, { step_scale, unit }: FitRowProps['param']): string | null {
  return typeof step === 'number' && step_scale !== null ? `= ${significant(step * step_scale, 3)}${unitText(unit) ? ` ${unitText(unit)}` : ''}` : null;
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

function PriorBox({ path, none, disabled, ...choice }: { path: Path; none: boolean; disabled: boolean } & Parameters<typeof ChoiceBox>[0]) {
  const bad = useProblemsAt([...path, 'prior'], true) === 'error';
  return <ChoiceBox {...choice} faint={none} bad={bad} disabled={disabled} />;
}

// A number of a prior, after its name
function PriorNumber({ path, node, name, value, label, onChange }: { path: Path; node: Options | undefined; name: string; value: unknown; label: string; onChange: (value: number | undefined) => void }) {
  const bad = useProblemsAt(path) === 'error';
  return (
    <label title={optionAbout(node, name)}>
      {optionTitle(node, name)}
      <NumberInput value={numberOf(value) ?? undefined} label={label} placeholder={typeof node?.default === 'number' ? String(node.default) : 'needed'} chars={CHARS.limit} settled bad={bad} onChange={onChange} onClear={() => value !== undefined && onChange(undefined)} />
    </label>
  );
}

// A number that the fitter takes of a free parameter, on a line of its
// own, and what it comes to
function OwnNumber({ path, title, about, given, label, value, disabled, onChange, children }: { path: Path; title: string; about: string; given: number | null; label: string; value: unknown; disabled: boolean; onChange: (value: number | undefined) => void; children: ReactNode }) {
  const bad = useProblemsAt(path) === 'error';
  return (
    <>
      <span className="fp-label" title={about}>
        {title}
      </span>
      <NumberInput
        value={numberOf(value) ?? undefined}
        label={label}
        placeholder={value === SEVERAL ? SEVERAL : bad ? 'needed' : given === null ? 'auto' : String(given)}
        chars={CHARS.option}
        settled
        bad={bad}
        disabled={disabled}
        onChange={onChange}
        onClear={() => value !== undefined && onChange(undefined)}
      />
      {children && <span className="fp-comes-to">{children}</span>}
    </>
  );
}

// What solved values are, to a fit
const SOLVED_NOTE = 'Solved: each value comes from the data, by exact formulas at every step of the fit; not a free parameter';

// The prior of solved values, as the file has it
function SolvePrior({ solve, defs }: { solve: Options; defs: Defs | undefined }) {
  const { type, ...options } = solve;
  return (
    <>
      <span className="fp-label">Prior</span>
      <span className="fp-wide fp-from">{priorText(titleOf(defs, 'solve', String(type)), options)}</span>
    </>
  );
}

// Whether a flux scale is solved from the data, or has values of its own
function Solved({ param, setting, onSolved }: FitRowProps) {
  const solved = setting.kind === 'solved';
  const [data, own] = ['from the data', 'no: its own value'];
  return (
    <>
      <span className="fp-label" title={SOLVED_NOTE}>
        Solved
      </span>
      <div className="fp-wide">
        <ChoiceBox
          label={`Whether ${param.title ?? param.name} is solved`}
          text={solved ? data : own}
          faint={!solved}
          entries={[
            { label: data, current: solved, onClick: () => solved || onSolved(true) },
            { label: own, current: !solved, onClick: () => solved && onSolved(false) },
          ]}
        />
      </div>
    </>
  );
}

// What it is tied to: another parameter, chosen by the titles of the
// list, or an expression (typed in its box)
function TiedTo({ param, setting, ties, onTie }: FitRowProps) {
  const tied = setting.kind === 'tied' ? setting.expression.trim() : null;
  const none = 'none: its own value';
  const titled = (p: Param) => p.title ?? p.name;
  const group = ties.find(({ params }) => params.some((p) => p.name === tied));
  const other = group?.params.find((p) => p.name === tied);
  return (
    <>
      <span className="fp-label" title={'It takes the value of another parameter, also of another galaxy, as the fit changes it.\nOne of its unit is chosen here; T types an expression (e.g. 2 * gas_incl)'}>
        Tied to
      </span>
      <div className="fp-wide">
        <ChoiceBox
          label={`What ${titled(param)} is tied to`}
          text={group && other ? `${titled(other)} · ${group.title}` : tied !== null ? `= ${tied}` : none}
          faint={tied === null}
          entries={[
            { label: none, current: tied === null, onClick: () => onTie(null) },
            ...ties.flatMap(({ title, params }) => [{ section: title }, ...params.map((p) => ({ label: titled(p), description: p.name, current: p.name === tied, onClick: () => onTie(p.name) }))]),
          ]}
        />
      </div>
    </>
  );
}

// What gives it its properties; the fit's own can be taken out
function From({ param, from, onTakeOut }: FitRowProps) {
  return (
    <>
      <span className="fp-label">Set by</span>
      <span className="fp-wide fp-from" data-own={onTakeOut !== null || undefined}>
        {from ?? 'its default'}
        {onTakeOut && (
          <button type="button" className="fx-from-x" aria-label={`Take the value of this fit of ${param.name} out`} title="Take it out: back to the value before" onClick={onTakeOut}>
            ×
          </button>
        )}
      </span>
    </>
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
  const text = type === undefined ? 'Several priors' : `Prior: ${priorText(titleOf(defs, 'prior', String(type)), options)}`;
  return (
    <svg className="fp-prior" data-bad={bad || undefined} viewBox="0 0 13 10" role="img" aria-label={text}>
      <title>{text}</title>
      <path d="M1 9c3 0 3-8 5.5-8S9 9 12 9" />
    </svg>
  );
}
