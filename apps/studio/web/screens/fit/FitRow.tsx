// A parameter of a fit as a row of its list: its title and unit, its value
// (the start of a free one), its limits, and whether the fit frees it, in
// the columns of the list. Nothing of it moves as it is freed or opened.
//
// Opened, under them: its name in the files, a slider whose walls are its
// limits (dragged too), its prior, the numbers of its own that the fitter
// takes (see FreeOptions), and what gives it its properties. A limit it is
// not given is that of its description, shown faint. What the library
// finds wrong with an option marks the box of that option (see Problems),
// which stays as typed.
//
// One of several values (e.g. one per ring) has the same row, its limits
// and options one for all of them, but its values, which its galaxy sets;
// of a tie, its expression.
import { freeOption, limitedSpan, limitsOf, naturalSpan, SEVERAL, withFreeOption, withValues, type Param, type Setting } from '../../components/params';
import { placeIn, TitleOf, useSpan, valueIn } from '../../components/ParamRow';
import { useProblemsAt } from '../../components/Problems';
import { significant } from '../../components/format';
import { isObject, memberOf, optionAbout, optionTitle, propertiesOf, titleOf, typesOf, type Defs, type Options, type Path } from '../../components/schema';
import { ChoiceBox, dragsAlong, NumberInput, Track, trackPlace } from '../../components/ui/rows';
import { isValid } from '../../components/values';
import type { FreeOptions } from './fitter';

// The characters that the boxes of a row show, at most
const CHARS = { value: 8, limit: 7, option: 8 };

export interface FitRowProps {
  param: Param;
  setting: Setting;
  property: unknown;
  // The path of its property in the setup, of its problems
  path: Path;
  // The half-width of the field (arcsec), for the span of its slider
  field: number;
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
}

export function FitRow(props: FitRowProps) {
  const { param, setting, property, path, open, onOpen, current, onFree, onSet } = props;
  const free = setting.kind === 'free';
  const badValue = useProblemsAt(free ? [...path, 'value'] : path, true) === 'error';
  const name = param.title ?? param.name;
  const several = param.size > 1;
  return (
    <div
      className="sh-row sh-opens fp-row"
      data-open={open || undefined}
      data-current={current || undefined}
      onClick={(event) => {
        if (!(event.target as HTMLElement).closest('input, button, .sh-track, .fp-name')) onOpen();
      }}
    >
      <div className="sh-title">
        <b title={[name, param.desc].filter(Boolean).join('\n')}>
          <TitleOf title={name} unit={param.unit} />
        </b>
        {free && <PriorMark {...props} />}
      </div>
      {setting.kind === 'tied' || setting.kind === 'other' ? (
        <span className="sh-num ob-ro fx-ro fp-tie" title={setting.kind === 'tied' ? 'Tied: its value follows the expression' : 'Set in the file'}>
          {settingText(setting)}
        </span>
      ) : (
        <>
          {several ? (
            <span className="sh-num ob-ro fp-value" title={`${param.size} values (e.g. one per ring), which its galaxy sets`}>
              {settingText(setting)}
            </span>
          ) : (
            <NumberInput
              className="fp-value"
              value={setting.values[0]}
              label={name}
              placeholder={badValue ? 'needed' : 'none'}
              chars={CHARS.value}
              bad={badValue}
              onChange={(v) => onSet(withValues(property, param, [v]))}
            />
          )}
          <LimitBox {...props} end="min" />
          <LimitBox {...props} end="max" />
          <button type="button" className="fp-free" role="checkbox" aria-checked={free} aria-label={`${name}: free in the fit`} title={free ? 'Free: click to fix it at its value' : 'Fixed: click to free it'} onClick={() => onFree(!free)}>
            <svg viewBox="0 0 12 12" aria-hidden="true">
              <path d="M2.5 6.5 5 9l4.5-6" />
            </svg>
          </button>
        </>
      )}
      {open && (
        <div className="fp-more">
          <span className="fp-name" title="Its name in the files">
            {param.name}
          </span>
          {!several && (setting.kind === 'fixed' || setting.kind === 'free') && setting.values.length > 0 && <LimitTrack {...props} value={setting.values[0]} free={free} />}
          {(setting.kind === 'fixed' || setting.kind === 'free') && <FreeLines {...props} free={free} />}
          <From {...props} />
        </div>
      )}
    </div>
  );
}

// Several values in a box: the first and the last (e.g. along the rings)
function endsText(values: number[]): string {
  if (values.length === 0) return 'none';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((v) => v === first) ? significant(first, 4) : `${significant(first, 3)}…${significant(last, 3)}`;
}

// What a setting gives a parameter, as text
export function settingText(setting: Setting): string {
  return setting.kind === 'tied' ? `= ${setting.expression}` : setting.kind === 'other' ? 'set in the file' : endsText(setting.values);
}

function numberOf(value: unknown): number | null {
  return typeof value === 'number' ? value : null;
}

// Its limits in the fit, those of its description where it has none
function limits({ param, property }: Pick<FitRowProps, 'param' | 'property'>): [number | null, number | null] {
  return limitsOf(param, [numberOf(freeOption(property, 'min')), numberOf(freeOption(property, 'max'))]);
}

// The min or the max of a free parameter, typed, or cleared (then that of
// its description, if any); the room of it, of a fixed one
function LimitBox({ param, setting, property, path, end, onSet }: FitRowProps & { end: 'min' | 'max' }) {
  const bad = useProblemsAt([...path, end]) === 'error';
  if (setting.kind !== 'free') return <span />;
  const own = freeOption(property, end);
  const given = limitsOf(param, [null, null])[end === 'min' ? 0 : 1];
  const set = (v: number | undefined) => onSet(withFreeOption(property, end, v));
  return (
    <NumberInput
      className="fp-limit"
      value={numberOf(own) ?? undefined}
      label={`${end === 'min' ? 'Min' : 'Max'} of ${param.title ?? param.name}`}
      placeholder={own === SEVERAL ? SEVERAL : given !== null ? String(given) : bad ? 'needed' : 'none'}
      title={own === undefined && !bad ? (given !== null ? `The ${end} of its description: type another to change it` : `No ${end}: type one to set it`) : undefined}
      chars={CHARS.limit}
      settled
      bad={bad}
      onChange={set}
      onClear={() => own !== undefined && set(undefined)}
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
        <OwnNumber key={key} path={[...path, key]} title={title} about={given === null && unset ? `${about}\nWithout one: ${unset}` : about} given={given} label={`${title}: ${name}`} value={freeOption(property, key)} disabled={!free} onChange={(v) => onSet(withFreeOption(property, key, v))} />
      ))}
    </div>
  );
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

// A number that the fitter takes of a free parameter, on a line of its own
function OwnNumber({ path, title, about, given, label, value, disabled, onChange }: { path: Path; title: string; about: string; given: number | null; label: string; value: unknown; disabled: boolean; onChange: (value: number | undefined) => void }) {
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

// The mark of a prior, after its title: a small curve, which says it
function PriorMark({ property, path, defs }: FitRowProps) {
  const bad = useProblemsAt([...path, 'prior']) === 'error';
  const prior = freeOption(property, 'prior');
  if (prior === undefined) return null;
  const { type, ...options }: Options = isObject(prior) ? prior : {};
  const text = type === undefined ? 'Several priors' : `Prior: ${[titleOf(defs, 'prior', String(type)), ...Object.entries(options).map(([key, v]) => `${key} ${v}`)].join(', ')}`;
  return (
    <svg className="fp-prior" data-bad={bad || undefined} viewBox="0 0 13 10" role="img" aria-label={text}>
      <title>{text}</title>
      <path d="M1 9c3 0 3-8 5.5-8S9 9 12 9" />
    </svg>
  );
}
