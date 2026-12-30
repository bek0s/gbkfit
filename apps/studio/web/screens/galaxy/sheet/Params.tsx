// The parameters of a galaxy as one list, which the keyboard moves
// through: each a row (see ParamLine), in sections by what owns it (a part of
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
import { componentName, componentsOf } from '@/entities/galaxy/components';
import { partsOfType } from '@/entities/galaxy/parts';
import type { Param } from '@/entities/parameter/param';
import { settingOf } from '@/entities/parameter/setting';
import { MassScales } from '@/features/parameters/MassScales';
import { Finder } from '@/features/parameters/Finder';
import { getAt, type Options } from '@/shared/lib/options';
import { searchOf } from '@/shared/lib/search';
import { Segments } from '@/shared/ui/field/Segments';
import { useRowList } from '@/shared/ui/hooks/useRowList';
import { RowList, RowOfList } from '@/shared/ui/list/RowList';
import { PlainSection, SectionHead } from '@/shared/ui/sheet/PlainSection';
import { Note } from '@/shared/ui/state/Note';
import { useGalaxySheet } from './context';
import { ParamLine } from './ParamLine';
import styles from './Params.module.css';

type Filter = 'all' | 'changed' | 'tied' | 'ring';

const FILTERS: { value: Filter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'changed', label: 'Changed' },
  { value: 'tied', label: 'Tied' },
  { value: 'ring', label: 'Per ring' },
];

// The parameters of an owner, a section of the list
interface OwnerSection {
  key: string;
  title: string;
  // (none: of no component)
  colour?: string;
  params: Param[];
}

// The section of a parameter: its component and the part of it (its frame,
// for those of the component itself), a part of the mass, or the galaxy
function ownerSectionOf(
  param: Param,
  options: Options,
  colours: string[],
  titleOf: (component: Options, option: string) => string,
): Omit<OwnerSection, 'params'> {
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

export function Params() {
  const { draft, options, params, properties, defs, types, colours, masses } = useGalaxySheet();
  const saved = draft.saved?.properties ?? {};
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
  const byKey = new Map<string, OwnerSection>();
  for (const p of shown) {
    const of = ownerSectionOf(p, options, colours.components, titleOf);
    const section = byKey.get(of.key);
    if (section) section.params.push(p);
    else byKey.set(of.key, { ...of, params: [p] });
  }
  const sections = [...byKey.values()];
  const order = sections.flatMap((section) => section.params.map((p) => p.name));
  const toggle = (name: string) => setOpened((was) => (was === name ? null : name));
  const rows = useRowList(order, (event, name, typeIn) => {
    if (event.key === 'Escape' && opened !== null) {
      setOpened(null);
      event.preventDefault();
    }
    if (event.key !== 'Enter' && event.key.toLowerCase() !== 't') return;
    event.preventDefault();
    const several =
      settings.get(name)!.kind !== 'tied' && params.some((p) => p.name === name && p.size > 1);
    if (event.key === 'Enter' && several) toggle(name);
    else typeIn();
  });

  // (the part of the mass whose last parameter shown is one, by name)
  const massAfter = (p: Param, inPiece: Param[]) =>
    inPiece.at(-1) === p ? massOf(p, options) : null;

  const count = (f: Filter) => found.filter((p) => matches(p, f)).length;
  return (
    <>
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
      <RowList label="The parameters" rows={rows}>
        {sections.length === 0 && (
          <Note small className={styles.none}>
            {params.length
              ? 'None found'
              : draft.isReading
                ? 'Reading the parameters…'
                : 'No parameters yet'}
          </Note>
        )}
        {sections.map((section) => (
          <PlainSection key={section.key}>
            <SectionHead>
              {section.colour && (
                <i className={styles.dot} style={{ background: `var(--${section.colour})` }} />
              )}
              {section.title}
            </SectionHead>
            {section.params.map((p) => {
              const mass = massAfter(p, section.params);
              return (
                <RowOfList key={p.name} name={p.name}>
                  <ParamLine
                    param={p}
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
                </RowOfList>
              );
            })}
          </PlainSection>
        ))}
      </RowList>
    </>
  );
}
