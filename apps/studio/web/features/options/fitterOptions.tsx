// The rows of a fitter, for the screen of a fitter (see FitterScreen) and for the recipe of a fit
// (see RecipeTab): the row that chooses its type, from a menu with the fitters of the library by
// family, and a row for each option of the type (see OptionRows). Options that are rarely set are
// hidden at first.
import { useLibrary } from '@/entities/library/queries';
import { retyped } from '@/entities/library/newItems';
import {
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  typesOf,
  type Defs,
  type Schema,
  type TypeChoice,
} from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import type { FitterKind } from '@/shared/api/contract';
import { isObject, withKey, type Options, type Path } from '@/shared/lib/options';
import { ChoiceBox } from '@/shared/ui/field/Select';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { Row } from '@/shared/ui/sheet/Row';
import { useOptionsScope } from './context';
import { OptionRows } from './OptionRow';
import { readingOf } from './reading';

// The options of the fitter of a fit, or of the fitter inside a multistart. The fitter is given by
// its options or by the name of a piece. Undefined until the piece is read; null if there is no
// fitter.
export function useFitterOptions(project: string, fitter: unknown): Options | null | undefined {
  const piece = usePiece(project, 'fitters', typeof fitter === 'string' ? fitter : null).data;
  if (isObject(fitter)) return fitter;
  if (typeof fitter !== 'string') return null;
  return piece?.content;
}

// What a fitter uses of a free parameter besides its value, its limits and its prior (see
// FreeElement in the library).
//
// `numbers` are the options that are numbers, e.g. the step of the finite differences of least
// squares. `given` is the value that the fitter uses if the option is not set. It is null if the
// fitter does something else, which `unset` then says (see config_unset in the library).
//
// `samples` says whether the fitter is a sampler. A sampler gives a parameter without a prior a
// uniform prior between its limits.
export interface FreeOptions {
  numbers: {
    key: string;
    title: string;
    about: string;
    given: number | null;
    unset: string | null;
  }[];
  samples: boolean;
}

// The options of a free parameter that every fitter uses
const COMMON = ['value', 'min', 'max', 'prior'];

// What the fitter of a fit uses of a free parameter. For a fitter that runs another one, e.g. a
// multistart, it is what the inner fitter uses.
export function useFreeOptions(
  project: string,
  fitter: unknown,
  defs: Defs | undefined,
): FreeOptions {
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  const kindOf = (options: Options | null | undefined) =>
    kinds.find((kind) => kind.type === options?.type);
  const outer = useFitterOptions(project, fitter);
  const inner = useFitterOptions(project, outer?.local);
  const options = kindOf(outer)?.properties === null ? inner : outer;
  const kind = kindOf(options);
  const own = propertiesOf(memberOf(defs, 'fitter', options?.type));
  const all = propertiesOf(defs?.FreeElement);
  const number = (value: unknown) => (typeof value === 'number' ? value : null);
  return {
    numbers: (kind?.properties ?? [])
      .filter((key) => !COMMON.includes(key))
      .map((key) => ({
        key,
        title: optionTitle(all[key], key),
        about: optionAbout(all[key], key),
        given: number(options?.[key]) ?? number(own[key]?.default),
        unset: typeof own[key]?.unset === 'string' ? own[key].unset : null,
      })),
    samples: kind?.provides.includes('posterior') ?? false,
  };
}

// The entries of the menu of fitter types, in groups by family, each with a description. A change
// of the type keeps the options that the new type has too (see retyped).
function fitterTypeEntries(
  kinds: FitterKind[],
  types: TypeChoice[],
  defs: Defs,
  options: Options | null,
  onChange: (options: Options) => void,
): MenuEntry[] {
  const entries: MenuEntry[] = [];
  let family: string | null = null;
  for (const kind of kinds) {
    const choice = types.find((t) => t.value === kind.type);
    if (!choice) continue;
    if (kind.family_title !== family) entries.push({ section: (family = kind.family_title) });
    entries.push({
      label: choice.label,
      description: choice.description,
      current: choice.value === options?.type,
      onClick: () =>
        choice.value !== options?.type &&
        onChange(retyped(defs, 'fitter', options ?? {}, choice.value)),
    });
  }
  return entries;
}

// The row of a fitter. It shows the name of the fitter, if this is a piece of the project, or its
// type. The menu has the entries in `others`, e.g. the fitters of the project, and then the types
// of the library.
export function FitterRow({
  options,
  name = null,
  others = [],
  onChange,
}: {
  // Null if there is no fitter
  options: Options | null;
  name?: string | null;
  others?: MenuEntry[];
  onChange: (options: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  const types = typesOf(defs, 'fitter');
  const type = types.find(({ value }) => value === options?.type);
  // A fitter of the project is not changed here. If the user chooses a type, a new fitter starts
  // without its options.
  const own = name === null ? options : null;
  const isNone = name === null && options === null;
  return (
    <Row
      heading
      label="Fitter"
      control={
        <ChoiceBox
          label="The fitter"
          text={name ?? type?.label ?? (isNone ? 'None' : String(options?.type ?? 'Choose'))}
          title={type?.description}
          faint={isNone}
          width={368}
          searchable
          entries={[...others, ...fitterTypeEntries(kinds, types, defs, own, onChange)]}
        />
      }
    />
  );
}

// The options that are rarely set, by their names in the library: stopping criteria, step and
// report settings, and the numerics of the errors. They are hidden until the user asks for them.
const SELDOM = new Set([
  'ftol',
  'xtol',
  'gtol',
  'tolfun',
  'tolx',
  'dlogz',
  'dlogz_init',
  'frac_remain',
  'f_live',
  'min_ess',
  'timeout',
  'step',
  'f_scale',
  'bipop',
  'thin',
  'width',
  'light_mode',
  'n_batch',
  'batch',
  'max_points',
  'discard_exploration',
  'new_level_interval',
  'save_interval',
  'thread_steps',
  'backtracking',
  'beta',
  'min_rows',
  'laplace_samples',
  'rcond',
  'seed',
  'verbose',
]);

// The rows of the options of a fitter, in the order of the schema, followed by the options of its
// errors. The type has its own row (see FitterRow). A line shows and hides the options that are
// rarely set. A type that the library does not have has no rows.
export function FitterOptionRows({
  options,
  path,
  onChange,
}: {
  options: Options;
  path: Path;
  onChange: (options: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const member = memberOf(defs, 'fitter', options.type);
  if (!member) return null;
  // The options in a group, e.g. those of the uncertainty, have their rows here too. The title of
  // the group is only a caption over them.
  const properties = propertiesOf(member);
  const groupOf = (key: string): Schema | null => {
    const reading = readingOf(properties[key], undefined, defs);
    return reading.kind === 'group' ? reading.node : null;
  };
  const keys = Object.keys(properties).filter((key) => key !== 'type');
  const parts = [
    {
      path,
      node: member,
      keys: keys.filter((key) => !groupOf(key)),
      value: options,
      set: onChange,
    },
    ...keys.flatMap((key) => {
      const node = groupOf(key);
      const value = isObject(options[key]) ? options[key] : {};
      return node
        ? [
            {
              path: [...path, key],
              node,
              keys: Object.keys(propertiesOf(node)),
              value,
              set: (next: Options) =>
                onChange(withKey(options, key, Object.keys(next).length ? next : undefined)),
            },
          ]
        : [];
    }),
  ];
  const rows = (seldom: boolean) =>
    parts.map((part) => (
      <OptionRows
        key={part.path.join('.')}
        node={part.node}
        keys={part.keys.filter((key) => SELDOM.has(key) === seldom)}
        value={part.value}
        onChange={part.set}
        path={part.path}
      />
    ));
  const more = parts.flatMap((part) =>
    part.keys.filter((key) => SELDOM.has(key)).map((key) => part.value[key]),
  );
  return (
    <>
      {rows(false)}
      {more.length > 0 && (
        <MoreRows
          id={`fitter-more-${path.join('-')}`}
          title="More options"
          summary={countText(more.filter((value) => value != null).length)}
        >
          {rows(true)}
        </MoreRows>
      )}
    </>
  );
}

// The options of a fitter in a few words, e.g. 'Walkers 64 · Steps 20000', in the order of the
// schema. Only numbers, words and switches show their values.
export function fitterOptionsText(defs: Defs | undefined, options: Options): string {
  const member = memberOf(defs, 'fitter', options.type);
  const properties = propertiesOf(member);
  const keys = [...Object.keys(properties), ...Object.keys(options)].filter(
    (key, i, all) => key !== 'type' && key in options && all.indexOf(key) === i,
  );
  return keys
    .map((key) => {
      const title =
        typeof properties[key]?.title === 'string' ? (properties[key].title as string) : key;
      const value = options[key];
      return typeof value === 'number' || typeof value === 'string'
        ? `${title} ${value}`
        : typeof value === 'boolean'
          ? `${title} ${value ? 'yes' : 'no'}`
          : title;
    })
    .join(' · ');
}
