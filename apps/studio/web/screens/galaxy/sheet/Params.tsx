// The parameters of a galaxy as one list, in sections by their owner: a part of a component, a part
// of the mass, or the galaxy. A search finds parameters by title or name. Filters show only those
// that have changed since the save, are tied, or have a value per ring.
//
// Keys, while the list has the focus: Up and Down move. A digit or a minus begins a new value, and
// Enter sets it. T writes in the box, e.g. an expression. Enter unfolds or folds several values, or
// writes in the box of a single value. Escape folds the values, or leaves the box. / goes to the
// search.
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

// A section of the list: the parameters of one owner
interface OwnerSection {
  key: string;
  title: string;
  // The colour of the component; absent for any other owner
  colour?: string;
  params: Param[];
}

// The section that a parameter belongs to. The parameters that belong to a component itself, not to
// one of its parts, are its frame.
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

// The name of the part of the mass that owns a parameter; null if the owner is no part of the mass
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
  // The sections are in the order of their first parameters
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

  // The part of the mass whose scales follow this parameter; null if the parameter is not the last
  // shown of such a part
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
