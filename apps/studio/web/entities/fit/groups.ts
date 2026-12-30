// The parameters of a fit in groups, as the sheets list them, and the number of free parameters. A
// group has the parameters of a component of a galaxy, of a part of its mass, of a piece of a lens,
// or of an observation.
import { componentName, componentsOf, ringRadii } from '@/entities/galaxy/components';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { titled, type Defs } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import { settingOf, type Setting } from '@/entities/parameter/setting';
import type { ResultValue, SetupParameter } from '@/shared/api/contract';
import { inSentence } from '@/shared/lib/format';
import { asList, type Options } from '@/shared/lib/options';
import { itemsOf } from './recipe/items';

// A parameter of the setup, as the server describes it. Its owner is the path of the option that
// makes it, e.g. ['galaxies', 0, 'components', 1].
export type SetupParam = SetupParameter;

// A group of parameters or of their values. The title is the name of the owner, e.g. a component of
// a galaxy, and `sub` says what it is.
export interface Group<P> {
  key: string;
  title: string;
  sub: string;
  params: P[];
}

type Made = Pick<SetupParam, 'owner' | 'item'>;

// The options of the galaxies and lenses of a fit, in their order; null for those that are not read
// yet
interface Models {
  galaxies: (Options | null)[];
  lenses: (Options | null)[];
}

// The options of the galaxies or the lenses in the recipe of a run, which contains the options of
// all pieces
export function modelsInPlace(recipe: Options, section: 'galaxies' | 'lenses'): Options[] {
  return itemsOf(recipe, section).map(({ options }) => options ?? {});
}

// The parameters or their values in groups. The groups are in the order of their first parameters.
export function groupsOf<P extends Made>(
  params: P[],
  setup: Options,
  models: Models,
  defs: Defs | undefined,
): Group<P>[] {
  const groups = new Map<string, Group<P>>();
  for (const p of params) {
    const g = groupOf(p, setup, models, defs);
    const group = groups.get(g.key);
    if (group) group.params.push(p);
    else groups.set(g.key, { ...g, params: [p] });
  }
  return [...groups.values()];
}

// The values of the result of a run in groups. Values without a title are left out. They are
// derived values, or the library cannot set up the recipe.
export function valueGroups(
  values: ResultValue[],
  recipe: Options | null | undefined,
  defs: Defs | undefined,
): Group<ResultValue>[] {
  if (!recipe) return [];
  const models = {
    galaxies: modelsInPlace(recipe, 'galaxies'),
    lenses: modelsInPlace(recipe, 'lenses'),
  };
  return groupsOf(
    values.filter(({ title }) => title !== null),
    recipe,
    models,
    defs,
  );
}

// The group of a parameter. For a galaxy it is a component with its type, a part of the mass, or
// the galaxy itself. For a lens it is a piece or the lens itself. Otherwise it is the item that the
// parameter belongs to, e.g. an observation with an offset.
function groupOf(
  param: Made,
  setup: Options,
  { galaxies, lenses }: Models,
  defs: Defs | undefined,
): { key: string; title: string; sub: string } {
  const [section, index, part, at] = param.owner;
  const several = itemsOf(setup, 'galaxies').length > 1;
  if (section === 'galaxies' && typeof index === 'number') {
    const item = itemsOf(setup, 'galaxies')[index];
    const prefix = several ? `${item?.name ?? `galaxy ${index + 1}`} · ` : '';
    const options = galaxies[index];
    if (part === 'components' && typeof at === 'number') {
      const component = options ? componentsOf(options)[at] : undefined;
      const type =
        component && typeof component.type === 'string'
          ? inSentence(titled(defs, 'component', component.type).label)
          : '';
      return {
        key: `g${index}/c${at}`,
        title: `${prefix}${componentName(component, at)}`,
        sub: type,
      };
    }
    if (part === 'mass') {
      const mass = options && typeof at === 'number' ? asList(options.mass)[at] : undefined;
      if (!mass) return { key: `g${index}/mass`, title: `${prefix}mass`, sub: '' };
      return {
        key: `g${index}/m${at}`,
        title: `${prefix}mass · ${String(mass.name)}`,
        sub: inSentence(titled(defs, 'mass_component', String(mass.type)).label),
      };
    }
    return { key: `g${index}`, title: `${prefix}galaxy`, sub: '' };
  }
  if (section === 'lenses' && typeof index === 'number') {
    const lens = param.item || `lens ${index + 1}`;
    const piece =
      part === 'pieces' && typeof at === 'number' && lenses[index]
        ? piecesOf(lenses[index])[at]
        : undefined;
    if (!piece) return { key: `l${index}`, title: lens, sub: 'lens' };
    return {
      key: `l${index}/p${at}`,
      title: `${lens} · ${pieceName(piece)}`,
      sub: inSentence(titled(defs, 'lens_piece', String(piece.type)).label),
    };
  }
  return { key: `i/${param.item}`, title: param.item || 'other', sub: '' };
}

// The radii of the rings to which the values of a parameter belong; null if the parameter does not
// have one value for each ring
export function radiiOf(
  { owner: [section, galaxy, part, component], size }: SetupParam,
  galaxies: (Options | null)[],
): number[] | null {
  if (section !== 'galaxies' || part !== 'components') return null;
  const radii = ringRadii(componentsOf(galaxies[Number(galaxy)] ?? {})[Number(component)]?.rnodes);
  return size > 1 && radii.length === size ? radii : null;
}

// A parameter of a fit in the form of a parameter of its galaxy, with the owner relative to the
// galaxy
export function asParam(param: SetupParam): Param {
  return { ...param, owner: param.owner[0] === 'galaxies' ? param.owner.slice(2) : [] };
}

// The numbers of free, fixed, tied and solved parameters. Parameters with any other setting are not
// counted. If some free parameters have several values, e.g. one for each ring, the number of
// fitted values is given too.
export function paramCountsText(
  params: SetupParam[],
  settings: Setting[] = params.map((param) => settingOf(param.properties, param)),
): string {
  const count = (kind: Setting['kind']) =>
    settings.filter((setting) => setting.kind === kind).length;
  const [free, fixed, tied, solved] = [
    count('free'),
    count('fixed'),
    count('tied'),
    count('solved'),
  ];
  const values = settings.reduce(
    (sum, setting, i) => sum + (setting.kind === 'free' ? params[i].size - setting.held : 0),
    0,
  );
  const freed =
    values === free
      ? `${values} free`
      : `${values} free values (${free} parameter${free === 1 ? '' : 's'})`;
  return [
    freed,
    `${fixed} fixed`,
    tied && `${tied} tied`,
    solved && `${solved} solved from the data`,
  ]
    .filter(Boolean)
    .join(', ');
}
