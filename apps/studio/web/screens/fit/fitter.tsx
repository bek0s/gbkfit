// The parts of a fitter that its own screen (see FitterScreen) and the
// recipe of a fit (see Recipe) share: the menu of the fitters of the
// library, by family (each with what it is), and the options of a fitter
// of a type, a row each, by the schema of its type (see OptionRows).
import { blockPath, useFitterKinds, usePiece, useProject } from '../../api/queries';
import { isObject, memberOf, propertiesOf, retyped, type Defs, type Options, type TypeChoice } from '../../components/schema';
import type { MenuEntry } from '../../components/ui/overlays';
import { OptionRows, type RowsContext } from '../../components/OptionRows';

// A kind of fitter of the library, as the server says it (see /fitters)
export type FitterKind = NonNullable<ReturnType<typeof useFitterKinds>['data']>[number];

// The options of a fitter as a fit (or a fitter that runs another) gives
// it: written there, or, by its name, of the project (undefined: not read
// yet; null: none)
export function useFitterOptions(project: string, fitter: unknown): Options | null | undefined {
  const info = useProject(project).data;
  const piece = usePiece(typeof fitter === 'string' ? blockPath(project, info, 'fitters', fitter) : null).data;
  if (isObject(fitter)) return fitter;
  if (typeof fitter !== 'string') return null;
  return piece === undefined ? undefined : isObject(piece) ? piece : null;
}

// The step of the finite differences that free parameters take in a fit,
// by the option of its fitter: its title, what it is, and the one the
// fitter gives those without their own (null: it picks it)
export interface StepOption {
  title: string;
  desc: string | undefined;
  given: number | null;
}

// The step free parameters take with the fitter of a fit (of one that
// runs another, e.g. a multistart, that other); null: they take none
export function useStepOption(project: string, fitter: unknown, defs: Defs | undefined): StepOption | null {
  const kinds = useFitterKinds().data ?? [];
  const kindOf = (options: Options | null | undefined) => kinds.find((kind) => kind.type === options?.type);
  const outer = useFitterOptions(project, fitter);
  const inner = useFitterOptions(project, outer?.local);
  const options = kindOf(outer)?.properties === null ? inner : outer;
  if (!options || !kindOf(options)?.properties?.includes('step')) return null;
  const node = propertiesOf(memberOf(defs, 'fitter', options.type)).step;
  return {
    title: typeof node?.title === 'string' ? node.title : 'Step',
    desc: typeof node?.description === 'string' ? node.description : undefined,
    given: typeof options.step === 'number' ? options.step : null,
  };
}

// The entries of a menu of the types of fitters of the library: under the
// title of each family (in the order of the kinds), each by its title,
// with what it is; the current one marked. Another type keeps the options
// of the options given that it has too (see retyped).
export function fitterTypeEntries(kinds: FitterKind[], types: TypeChoice[], defs: Defs, options: Options | null, onChange: (options: Options) => void): MenuEntry[] {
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
      onClick: () => choice.value !== options?.type && onChange(retyped(defs, 'fitter', options ?? {}, choice.value)),
    });
  }
  return entries;
}

// The options of a fitter of the options given, a row each, in the order
// of the schema of its type (its type aside); none of a type the library
// has not
export function FitterOptionRows({ ctx, options, path, onChange }: { ctx: RowsContext; options: Options; path: (string | number)[]; onChange: (options: Options) => void }) {
  const member = memberOf(ctx.defs, 'fitter', options.type);
  if (!member) return null;
  return <OptionRows ctx={ctx} node={member} keys={fitterOptionKeys(ctx.defs, options)} value={options} onChange={onChange} path={path} />;
}

// The keys of the options of a fitter of its type, in the order of its
// schema, its type aside
export function fitterOptionKeys(defs: Defs | undefined, options: Options): string[] {
  const member = memberOf(defs, 'fitter', options.type);
  return Object.keys(propertiesOf(member)).filter((key) => key !== 'type');
}

// The options a fitter gives, in a few words: each by its title, with its
// value if it is a number, a word or a switch (e.g. 'Walkers 64 · Steps
// 20000'); in the order of the schema of its type
export function fitterOptionsText(defs: Defs | undefined, options: Options): string {
  const member = memberOf(defs, 'fitter', options.type);
  const properties = propertiesOf(member);
  const keys = [...Object.keys(properties), ...Object.keys(options)].filter((key, i, all) => key !== 'type' && key in options && all.indexOf(key) === i);
  return keys
    .map((key) => {
      const title = typeof properties[key]?.title === 'string' ? (properties[key].title as string) : key;
      const value = options[key];
      return typeof value === 'number' || typeof value === 'string' ? `${title} ${value}` : typeof value === 'boolean' ? `${title} ${value ? 'yes' : 'no'}` : title;
    })
    .join(' · ');
}
