// The parameters of a galaxy as one list, which the keyboard moves
// through: each a row (see ParamLine), in blocks by what owns it (a part of
// a component, the mass, the galaxy). A search finds them by title or name,
// and filters keep those changed since the save, tied, or with a value per
// ring.
//
// Keys, the list focused: Up and Down move; a digit (or a minus) starts
// typing the value, Enter sets it; T types in the box, e.g. an expression
// that ties it; Enter opens the values of one per ring (and closes them),
// or types in the box of another; Escape closes them, or leaves what is
// being typed; / finds.
import { useMemo, useState } from 'react';
import { componentName, componentsOf, ringRadii } from '@/entities/galaxy/components';
import type { MassScale } from '@/entities/galaxy/massScales';
import { partsOfType, type ComponentTypes } from '@/entities/galaxy/parts';
import { getAt, type Defs, type Options } from '@/entities/library/schema';
import { settingOf, type Param } from '@/entities/parameter/params';
import { MassScales } from '@/features/parameters/MassScales';
import { Finder } from '@/features/parameters/ParamList';
import { searchOf } from '@/shared/lib/search';
import { Segments } from '@/shared/ui/field/Segments';
import { useRowList } from '@/shared/ui/hooks/useRowList';
import { SheetBlock, SheetHead } from '@/shared/ui/sheet/SheetBlock';
import { Note } from '@/shared/ui/state/Note';
import type { GalaxyDraft } from '../useGalaxyDraft';
import { ParamLine, type NumbersContext } from './Numbers';

type Filter = 'all' | 'changed' | 'tied' | 'ring';

const FILTERS: { value: Filter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'changed', label: 'Changed' },
  { value: 'tied', label: 'Tied' },
  { value: 'ring', label: 'Per ring' },
];

// The parameters of an owner, a block of the list
interface Block {
  key: string;
  title: string;
  // (none: of no component)
  colour?: string;
  params: Param[];
}

interface ParamsProps {
  draft: GalaxyDraft;
  field: number;
  // The scales of the components of its mass
  masses: MassScale[];
  colours: string[];
  types: ComponentTypes | undefined;
  defs: Defs | undefined;
}

// The block of a parameter: its component and the part of it (its frame,
// for those of the component itself), a part of the mass, or the galaxy
function blockOf(
  param: Param,
  options: Options,
  colours: string[],
  titleOf: (component: Options, option: string) => string,
): Omit<Block, 'params'> {
  const [section, index, option] = param.owner;
  if (section === 'components' && typeof index === 'number') {
    const component = componentsOf(options)[index] ?? {};
    const part = typeof option === 'string' ? titleOf(component, option).toLowerCase() : 'frame';
    return {
      key: `c${index}/${String(option ?? '')}`,
      title: `${componentName(component, index)}, ${part}`,
      colour: colours[index],
    };
  }
  const mass = massOf(param, options);
  return mass === null
    ? { key: 'galaxy', title: 'Galaxy' }
    : { key: `m${index}`, title: `Mass, ${mass}` };
}

// The part of the mass that a parameter is of, by name (null: of none)
function massOf({ owner: [section, index] }: Param, options: Options): string | null {
  return section === 'mass' ? String(getAt(options, ['mass', index, 'name'])) : null;
}

export function Params({ draft, field, masses, colours, types, defs }: ParamsProps) {
  const options = draft.value?.options ?? {};
  const properties = useMemo(() => draft.value?.properties ?? {}, [draft.value]);
  const saved = draft.saved?.properties ?? {};
  const params = draft.params;
  const ctx: NumbersContext = { draft, options, params, field };
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<Filter>('all');
  const [opened, setOpened] = useState<string | null>(null);

  const titleOf = (component: Options, option: string) =>
    partsOfType(defs, types, component.type)
      .flatMap((p) => [p, ...(p.heights ? [p.heights] : [])])
      .find((p) => p.option === option)?.title ?? option;
  const settings = useMemo(
    () => new Map(params.map((p) => [p.name, settingOf(properties, p)])),
    [params, properties],
  );
  const matches = (p: Param, f: Filter) => {
    if (f === 'tied') return settings.get(p.name)!.kind === 'tied';
    if (f === 'ring') return p.size > 1;
    if (f === 'changed')
      return JSON.stringify(properties[p.name]) !== JSON.stringify(saved[p.name]);
    return true;
  };
  const isFound = searchOf(query);
  const found = params.filter((p) => isFound(`${p.title ?? ''} ${p.name}`));
  const shown = found.filter((p) => matches(p, filter));
  // (in the order of their first parameters, each with all of its own)
  const byKey = new Map<string, Block>();
  for (const p of shown) {
    const of = blockOf(p, options, colours, titleOf);
    const block = byKey.get(of.key);
    if (block) block.params.push(p);
    else byKey.set(of.key, { ...of, params: [p] });
  }
  const blocks = [...byKey.values()];
  const order = blocks.flatMap((block) => block.params.map((p) => p.name));
  const toggle = (name: string) => setOpened((was) => (was === name ? null : name));
  const rows = useRowList(order, (event, name, typeIn) => {
    if (event.key === 'Escape') setOpened(null);
    if (event.key !== 'Enter' && event.key.toLowerCase() !== 't') return;
    event.preventDefault();
    const several =
      settings.get(name)!.kind !== 'tied' && params.some((p) => p.name === name && p.size > 1);
    if (event.key === 'Enter' && several) toggle(name);
    else typeIn();
  });

  // (the part of the mass whose last parameter shown is one, by name)
  const massAfter = (p: Param, inBlock: Param[]) =>
    inBlock.at(-1) === p ? massOf(p, options) : null;

  const count = (f: Filter) => found.filter((p) => matches(p, f)).length;
  return (
    <div className="gp">
      <Finder query={query} onQuery={setQuery} onLeave={rows.focus}>
        <Segments
          label="Which parameters"
          options={FILTERS.map((f) => ({
            value: f.value,
            label: draft.isReading ? f.label : `${f.label} ${count(f.value)}`,
          }))}
          value={filter}
          onChange={setFilter}
        />
      </Finder>
      <div
        className="gp-list"
        // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- the arrow keys walk its rows, which hold controls
        tabIndex={0}
        {...rows.listProps}
        aria-label="The parameters"
        aria-activedescendant={rows.current ? `gp-${rows.current}` : undefined}
      >
        {blocks.length === 0 && (
          <Note small className="gp-none">
            {params.length
              ? 'None found'
              : draft.isReading
                ? 'Reading the parameters…'
                : 'No parameters yet'}
          </Note>
        )}
        {blocks.map((block) => (
          <SheetBlock key={block.key}>
            <SheetHead>
              {block.colour && (
                <i className="gp-dot" style={{ background: `var(--${block.colour})` }} />
              )}
              {block.title}
            </SheetHead>
            {block.params.map((p) => {
              const mass = massAfter(p, block.params);
              const rings =
                p.owner[0] === 'components' && typeof p.owner[1] === 'number'
                  ? ringRadii(getAt(options, ['components', p.owner[1], 'rnodes']))
                  : [];
              return (
                <div key={p.name} id={`gp-${p.name}`} data-name={p.name}>
                  <ParamLine
                    ctx={ctx}
                    param={p}
                    rings={rings.length ? rings : null}
                    open={opened === p.name}
                    onOpen={() => toggle(p.name)}
                    current={rows.current === p.name}
                  />
                  {mass !== null && (
                    <MassScales
                      label={mass}
                      scales={masses.filter((scale) => scale.component === mass)}
                    />
                  )}
                </div>
              );
            })}
          </SheetBlock>
        ))}
      </div>
    </div>
  );
}
