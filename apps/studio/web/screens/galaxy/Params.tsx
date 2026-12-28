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
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { MassScales, type MassScale } from '../../components/MassScales';
import { settingOf, type Param } from '../../components/params';
import { getAt, type Defs, type Options } from '../../components/schema';
import { Segments } from '../../components/ui/inputs';
import type { GalaxyDraft } from './draft';
import { ParamLine, type NumbersContext } from './Numbers';
import { componentName, componentsOf, ringRadii } from './options';
import { partsOfType, type ComponentTypes } from './types';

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

export interface ParamsProps {
  draft: GalaxyDraft;
  field: number;
  // The scales of the components of its mass
  masses: MassScale[];
  colours: string[];
  types: ComponentTypes | undefined;
  defs: Defs | undefined;
}

// The block of a parameter: its component and the part of it (its frame,
// for those of the component itself), the mass, or the galaxy
function blockOf(param: Param, options: Options, colours: string[], titleOf: (component: Options, option: string) => string): Omit<Block, 'params'> {
  const [section, index, option] = param.owner;
  if (section === 'components' && typeof index === 'number') {
    const component = componentsOf(options)[index] ?? {};
    const part = typeof option === 'string' ? titleOf(component, option).toLowerCase() : 'frame';
    return { key: `c${index}/${String(option ?? '')}`, title: `${componentName(component, index)}, ${part}`, colour: colours[index] };
  }
  return section === 'mass' ? { key: 'mass', title: 'Mass' } : { key: 'galaxy', title: 'Galaxy' };
}

export function Params({ draft, field, masses, colours, types, defs }: ParamsProps) {
  const options = draft.state?.options ?? {};
  const properties = draft.state?.properties ?? {};
  const saved = draft.saved?.properties ?? {};
  const params = draft.params;
  const ctx: NumbersContext = { draft, options, params, field };
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<Filter>('all');
  const [selected, setSelected] = useState<string | null>(null);
  const [opened, setOpened] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const find = useRef<HTMLInputElement>(null);

  const titleOf = (component: Options, option: string) => partsOfType(defs, types, component.type).flatMap((p) => [p, ...(p.heights ? [p.heights] : [])]).find((p) => p.option === option)?.title ?? option;
  const settings = useMemo(() => new Map(params.map((p) => [p.name, settingOf(properties, p)])), [params, properties]);
  const matches = (p: Param, f: Filter) => {
    if (f === 'tied') return settings.get(p.name)!.kind === 'tied';
    if (f === 'ring') return p.size > 1;
    if (f === 'changed') return JSON.stringify(properties[p.name]) !== JSON.stringify(saved[p.name]);
    return true;
  };
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const found = params.filter((p) => words.every((w) => `${p.title ?? ''} ${p.name}`.toLowerCase().includes(w)));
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
  // (none at first, as every selection; the arrows then start at the top)
  const current = selected !== null && order.includes(selected) ? selected : null;

  // (the row selected in sight)
  useEffect(() => {
    if (current) list.current?.querySelector(`[data-name="${current}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [current]);
  // (/ finds, from anywhere on the page but a field)
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== '/' || (event.target instanceof HTMLElement && event.target.closest('input, textarea, [contenteditable]'))) return;
      event.preventDefault();
      find.current?.focus();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const toggle = (name: string) => setOpened((was) => (was === name ? null : name));
  const typeIn = (name: string) => list.current?.querySelector<HTMLInputElement>(`[data-name="${name}"] input.sh-num`)?.focus();
  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    // (a value typed in a row, set or left: the keys to the list again)
    if (event.target !== list.current) {
      if ((event.key === 'Enter' || event.key === 'Escape') && (event.target as HTMLElement).matches('input.sh-num')) requestAnimationFrame(() => list.current?.focus());
      return;
    }
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      const next = current === null ? 0 : order.indexOf(current) + step;
      setSelected(order[Math.max(0, Math.min(order.length - 1, next))] ?? null);
    } else if (current === null) return;
    else if (event.key === 'Enter' || event.key.toLowerCase() === 't') {
      event.preventDefault();
      const several = settings.get(current)!.kind !== 'tied' && params.some((p) => p.name === current && p.size > 1);
      if (event.key === 'Enter' && several) toggle(current);
      else typeIn(current);
    } else if (/^[0-9.-]$/.test(event.key)) {
      // (the key typed over the value of its box)
      typeIn(current);
    } else if (event.key === 'Escape') setOpened(null);
  };

  // (the component of the mass whose last parameter shown is one, by name)
  const massOf = (p: Param) => (p.owner[0] === 'mass' ? String(getAt(options, ['mass', p.owner[1], 'name'])) : null);
  const massAfter = (p: Param, inBlock: Param[]) => (massOf(p) !== null && inBlock.findLast((q) => massOf(q) === massOf(p)) === p ? massOf(p) : null);

  const count = (f: Filter) => found.filter((p) => matches(p, f)).length;
  return (
    <div className="gp">
      <div className="gp-finder">
        <label className="gp-find">
          <input ref={find} value={query} onChange={(event) => setQuery(event.currentTarget.value)} placeholder="Find" aria-label="Find a parameter" onKeyDown={(event) => event.key === 'Escape' && (setQuery(''), list.current?.focus())} />
          <kbd className="gp-kbd">/</kbd>
        </label>
        <Segments label="Which parameters" items={FILTERS.map((f) => ({ value: f.value, label: `${f.label} ${count(f.value)}` }))} value={filter} onChange={setFilter} />
      </div>
      <div
        className="gp-list"
        ref={list}
        tabIndex={0}
        onKeyDown={onKey}
        // (a click on a row, but on what takes the keys itself, gives them
        // to the list, at that row)
        onClick={(event) => {
          const target = event.target as HTMLElement;
          const row = target.closest<HTMLElement>('[data-name]');
          if (row) setSelected(row.dataset.name!);
          if (!target.closest('input, button, textarea')) list.current?.focus();
        }}
        aria-label="The parameters"
        aria-activedescendant={current ? `gp-${current}` : undefined}
      >
        {blocks.length === 0 && <p className="sh-note gp-none">{params.length ? 'None found' : 'No parameters yet'}</p>}
        {blocks.map((block) => (
          <section key={block.key} className="sh-block">
            <h2 className="sh-head">
              {block.colour && <i className="gp-dot" style={{ background: `var(--${block.colour})` }} />}
              {block.title}
            </h2>
            {block.params.map((p) => {
              const mass = massAfter(p, block.params);
              const rings = p.owner[0] === 'components' && typeof p.owner[1] === 'number' ? ringRadii(getAt(options, ['components', p.owner[1], 'rnodes'])) : [];
              return (
                <div key={p.name} id={`gp-${p.name}`} data-name={p.name}>
                  <ParamLine ctx={ctx} param={p} rings={rings.length ? rings : null} open={opened === p.name} onOpen={() => toggle(p.name)} current={current === p.name} />
                  {mass !== null && <MassScales label={mass} scales={masses.filter((scale) => scale.component === mass)} />}
                </div>
              );
            })}
          </section>
        ))}
      </div>
      {order.length > 0 && (
        <div className="gp-foot">
          <p className="gp-keys">
            <Keys keys={['↑', '↓']}>move</Keys>
            <Keys keys={['0–9']}>type the value</Keys>
            <Keys keys={['Enter']}>open one per ring</Keys>
          </p>
          <p className="gp-typing">
            <span>
              A number, or an expression: <code>2 * {params.find((p) => p.name.endsWith('_incl'))?.name ?? params[0].name}</code>
            </span>
            <Keys keys={['Enter']}>keep</Keys>
            <Keys keys={['Esc']}>leave</Keys>
          </p>
        </div>
      )}
    </div>
  );
}

// Keys, and what they do
function Keys({ keys, children }: { keys: string[]; children: ReactNode }) {
  return (
    <span>
      {keys.map((key) => (
        <kbd key={key} className="gp-kbd">
          {key}
        </kbd>
      ))}
      {children}
    </span>
  );
}
