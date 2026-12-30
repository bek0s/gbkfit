// The parameters of a fit as its sheets list them: by what makes them (a
// component of a galaxy, a part of its mass, a piece of a lens, an
// observation), and how many of them it frees.
import { componentName, componentsOf, ringRadii } from '@/entities/galaxy/components';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { titled, type Defs } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import { settingOf, type Setting } from '@/entities/parameter/setting';
import type { ResultValue, SetupParameter } from '@/shared/api/contract';
import { inSentence } from '@/shared/lib/format';
import { asList, type Options } from '@/shared/lib/options';
import { itemsOf } from './recipe/items';

// A parameter of the setup, as the server describes it: owner, the option
// of the setup that makes it (e.g. ['galaxies', 0, 'components', 1])
export type SetupParam = SetupParameter;

// A group of parameters, or of their values: what makes them (e.g. a
// component of a galaxy), by its name and what it is
export interface Group<P> {
  key: string;
  title: string;
  sub: string;
  params: P[];
}

type Made = Pick<SetupParam, 'owner' | 'item'>;

// The options of the galaxies and of the lenses of a fit, in their order
// (null: not read yet)
interface Models {
  galaxies: (Options | null)[];
  lenses: (Options | null)[];
}

// The options of the galaxies, or of the lenses, of the recipe of a run,
// which has its pieces in place
export function modelsInPlace(recipe: Options, section: 'galaxies' | 'lenses'): Options[] {
  return itemsOf(recipe, section).map(({ options }) => options ?? {});
}

// Parameters, or their values, by their groups, in the order of the first
// of each, with all of its own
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

// The values of the result of a run by what makes them; those without a
// title in none: they are derived, or of a recipe that the library cannot
// set up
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

// The group of a parameter: the component of a galaxy that makes it (its
// name, and its type), the part of its mass, or the rest of it; the piece of
// a lens or the rest of it; or the item it is of (e.g. an observation, of
// its offsets)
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

// The radii of the rings that the values of a parameter are of: those of
// its component, if it has one value for each (null: it has not)
export function radiiOf(
  { owner: [section, galaxy, part, component], size }: SetupParam,
  galaxies: (Options | null)[],
): number[] | null {
  if (section !== 'galaxies' || part !== 'components') return null;
  const radii = ringRadii(componentsOf(galaxies[Number(galaxy)] ?? {})[Number(component)]?.rnodes);
  return size > 1 && radii.length === size ? radii : null;
}

// A parameter of a fit, as one of the galaxy that makes it (its owner
// relative to it)
export function asParam(param: SetupParam): Param {
  return { ...param, owner: param.owner[0] === 'galaxies' ? param.owner.slice(2) : [] };
}

// How many parameters of a fit are free, fixed, tied and solved, of their
// settings (those set otherwise, e.g. by elements apart, in none); of the
// free ones their values too, all of which are fitted, if some have several
// (e.g. one per ring)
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
