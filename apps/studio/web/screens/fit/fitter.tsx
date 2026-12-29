// The parts of a fitter that its own screen (see FitterScreen) and the
// recipe of a fit (see RecipeTab) share: the menu of the fitters of the
// library, by family (each with what it is), and the options of a fitter
// of a type, a row each, by the schema of its type (see OptionRows), those
// seldom set shown as asked.
import { blockPath, useFitterKinds, usePiece, useProject } from '../../api/queries';
import {
  isObject,
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  retyped,
  withKey,
  type Defs,
  type Options,
  type Path,
  type Schema,
  type TypeChoice,
} from '../../components/schema';
import { countText, MoreRows } from '../../components/ui/more';
import type { MenuEntry } from '../../components/ui/overlays';
import { bareNode, OptionRows, type RowsContext } from '../../components/OptionRows';

// A kind of fitter of the library, as the server says it (see /fitters)
export type FitterKind = NonNullable<ReturnType<typeof useFitterKinds>['data']>[number];

// The options of a fitter as a fit (or a fitter that runs another) gives
// it: written there, or, by its name, of the project (undefined: not read
// yet; null: none)
export function useFitterOptions(project: string, fitter: unknown): Options | null | undefined {
  const info = useProject(project).data;
  const piece = usePiece(
    typeof fitter === 'string' ? blockPath(project, info, 'fitters', fitter) : null,
  ).data;
  if (isObject(fitter)) return fitter;
  if (typeof fitter !== 'string') return null;
  return piece === undefined ? undefined : isObject(piece) ? piece : null;
}

// What a fitter takes of a free parameter besides its value, its limits
// and its prior (see the library's FreeElement): numbers of its own (e.g.
// the step of the differences of least squares), each with its title,
// what it is, and the one that the fitter gives those without (null: it
// does what 'unset' says, if it does; see the library's config_unset);
// and whether one without a prior has one all the same, the
// uniform one between its limits (of a sampler)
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

// (the options of a free parameter that every fitter takes)
const COMMON = ['value', 'min', 'max', 'prior'];

// What the fitter of a fit takes of a free parameter (of one that runs
// another, e.g. a multistart, what that other takes)
export function useFreeOptions(
  project: string,
  fitter: unknown,
  defs: Defs | undefined,
): FreeOptions {
  const kinds = useFitterKinds().data ?? [];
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
    samples: kind?.gives.includes('posterior') ?? false,
  };
}

// The entries of a menu of the types of fitters of the library: under the
// title of each family (in the order of the kinds), each by its title,
// with what it is; the current one marked. Another type keeps the options
// of the options given that it has too (see retyped).
export function fitterTypeEntries(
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

// The options of the fitters seldom set (which are shown as asked; what
// they are is the library's): what stops them, how they step and report,
// and the numerics of their errors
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

// The options of a fitter of the options given, a row each, in the order
// of the schema of its type (its type aside), and those of its errors
// after them; those seldom set under a line that shows them; none of a
// type the library has not
export function FitterOptionRows({
  ctx,
  options,
  path,
  onChange,
}: {
  ctx: RowsContext;
  options: Options;
  path: Path;
  onChange: (options: Options) => void;
}) {
  const member = memberOf(ctx.defs, 'fitter', options.type);
  if (!member) return null;
  // (its options, and those of its groups, e.g. of its uncertainty, which
  // is no more than a caption of a few of them)
  const properties = propertiesOf(member);
  const groupOf = (key: string): Schema | null => {
    const node = bareNode(properties[key], ctx.defs);
    return isObject(node.properties) ? node : null;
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
        ctx={ctx}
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

// The options a fitter gives, in a few words: each by its title, with its
// value if it is a number, a word or a switch (e.g. 'Walkers 64 · Steps
// 20000'); in the order of the schema of its type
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
