// The parameters of a galaxy as one list, which the keyboard moves
// through: each a row (see ParamLine: its title and name, its value, its
// slider or what sets it), grouped by what owns it (a part of a component,
// the mass, the galaxy). A search finds them by title or name, and filters
// keep those changed since the save, tied, or with a value per ring.
//
// Keys, the list focused: Up and Down move; a digit (or a minus) starts
// typing the value, Enter sets it; T ties it to an expression; Enter opens
// what sets one of several values, or a tie (and closes it); Escape closes
// it, or leaves what is being typed; / finds.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { getAt, type Defs, type Options } from '../../components/schema';
import { componentName, componentsOf, ringRadii } from './options';
import { settingOf, type Param } from '../../components/params';
import type { GalaxyDraft } from './draft';
import { MassScales, type MassScale } from '../../components/MassScales';
import { TieBox } from '../../components/ParamRow';
import { ParamLine, type NumbersContext } from './Numbers';
import { partsOfType, type ComponentTypes } from './types';

type Filter = 'all' | 'changed' | 'tied' | 'ring';

const FILTERS: { value: Filter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'changed', label: 'Changed' },
  { value: 'tied', label: 'Tied' },
  { value: 'ring', label: 'Per ring' },
];

interface Group {
  key: string;
  label: string;
  colour: string;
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

// The group of a parameter: its component and the part of it (its frame,
// for those of the component itself), the mass, or the galaxy
function groupOf(param: Param, options: Options, colours: string[], titleOf: (component: Options, option: string) => string): { key: string; label: string; colour: string } {
  const [section, index, option] = param.owner;
  if (section === 'components' && typeof index === 'number') {
    const component = componentsOf(options)[index] ?? {};
    const name = componentName(component, index);
    const part = typeof option === 'string' ? titleOf(component, option).toLowerCase() : 'frame';
    return { key: `c${index}/${String(option ?? '')}`, label: `${name} · ${part}`, colour: `var(--${colours[index] ?? 'faint'})` };
  }
  if (section === 'mass') return { key: 'mass', label: 'mass', colour: 'var(--faint)' };
  return { key: 'galaxy', label: 'galaxy', colour: 'var(--faint)' };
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
  // (the row open, and the one whose tie is being typed)
  const [opened, setOpened] = useState<string | null>(null);
  const [tying, setTying] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const find = useRef<HTMLInputElement>(null);

  const titleOf = (component: Options, option: string) => partsOfType(defs, types, component.type).flatMap((p) => [p, ...(p.heights ? [p.heights] : [])]).find((p) => p.option === option)?.title ?? option;
  const settings = useMemo(() => new Map(params.map((p) => [p.name, settingOf(properties, p)])), [params, properties]);
  const matches = (p: Param, f: Filter) => {
    const setting = settings.get(p.name)!;
    if (f === 'tied') return setting.kind === 'tied';
    if (f === 'ring') return p.size > 1;
    if (f === 'changed') return JSON.stringify(properties[p.name]) !== JSON.stringify(saved[p.name]);
    return true;
  };
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const found = params.filter((p) => words.every((w) => `${p.title ?? ''} ${p.name}`.toLowerCase().includes(w)));
  const shown = found.filter((p) => matches(p, filter));
  // (in the order of their first parameters, each with all of its own)
  const byKey = new Map<string, Group>();
  for (const p of shown) {
    const g = groupOf(p, options, colours, titleOf);
    const group = byKey.get(g.key);
    if (group) group.params.push(p);
    else byKey.set(g.key, { ...g, params: [p] });
  }
  const groups = [...byKey.values()];
  const order = groups.flatMap((g) => g.params.map((p) => p.name));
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

  const setProperty = (name: string, next: unknown) =>
    draft.edit((s) => {
      const { [name]: _, ...rest } = s.properties;
      return { ...s, properties: next === undefined ? rest : { ...rest, [name]: next } };
    });
  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    // (a value typed in a row, set or left: the keys to the list again)
    if (event.target !== list.current) {
      if ((event.key === 'Enter' || event.key === 'Escape') && (event.target as HTMLElement).matches('.gp-list input.sh-num')) requestAnimationFrame(() => list.current?.focus());
      return;
    }
    if (current === null) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        setSelected(order[0] ?? null);
      }
      return;
    }
    const at = order.indexOf(current);
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      setSelected(order[Math.max(0, Math.min(order.length - 1, at + (event.key === 'ArrowDown' ? 1 : -1)))]);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      setOpened(opened === current ? null : current);
    } else if (event.key === 't' || event.key === 'T') {
      event.preventDefault();
      setTying(current);
    } else if (/^[0-9.-]$/.test(event.key)) {
      // (into the box of the row, the key typed over its value)
      list.current?.querySelector<HTMLInputElement>(`[data-name="${current}"] input.sh-num`)?.focus();
    } else if (event.key === 'Escape') setOpened(null);
  };

  // (the component of the mass whose last parameter shown is one, by name)
  const massOf = (p: Param) => (p.owner[0] === 'mass' ? String(getAt(options, ['mass', p.owner[1], 'name'])) : null);
  const massAfter = (p: Param, inGroup: Param[]) => (massOf(p) !== null && inGroup.findLast((q) => massOf(q) === massOf(p)) === p ? massOf(p) : null);

  const count = (f: Filter) => found.filter((p) => matches(p, f)).length;
  return (
    <div className="gp">
      <label className="gp-find">
        <input ref={find} value={query} onChange={(event) => setQuery(event.currentTarget.value)} placeholder="Find a parameter" aria-label="Find a parameter" onKeyDown={(event) => event.key === 'Escape' && (setQuery(''), list.current?.focus())} />
        <span className="gp-kbd">/</span>
      </label>
      <div className="gp-filters" role="group" aria-label="Which parameters">
        {FILTERS.map((f) => (
          <button key={f.value} type="button" aria-pressed={filter === f.value} onClick={() => setFilter(f.value)}>
            {f.label}
            <em>{count(f.value)}</em>
          </button>
        ))}
      </div>
      <div
        className="gp-list"
        ref={list}
        tabIndex={0}
        onKeyDown={onKey}
        // (a click on a row, but on what takes the keys itself: the keys to
        // the list; not one in what opens from a row, out of it)
        onClick={(event) => {
          const target = event.target as HTMLElement;
          if (list.current?.contains(target) && !target.closest('input, button, textarea')) list.current.focus();
        }}
        aria-label="The parameters"
        aria-activedescendant={current ? `gp-${current}` : undefined}
      >
        {groups.length === 0 && <p className="sh-note">{params.length ? 'None matches.' : 'No parameters: the library has not described the galaxy.'}</p>}
        {groups.map((g) => (
          <div key={g.key} className="gp-group">
            <div className="gp-ghead">
              <i style={{ background: g.colour }} />
              {g.label}
            </div>
            {g.params.map((p) => {
              const setting = settings.get(p.name)!;
              const mass = massAfter(p, g.params);
              const rings = p.owner[0] === 'components' && typeof p.owner[1] === 'number' ? ringRadii(getAt(options, ['components', p.owner[1], 'rnodes'])) : [];
              return (
                <div key={p.name} id={`gp-${p.name}`} data-name={p.name}>
                  <ParamLine
                    ctx={ctx}
                    param={p}
                    rings={rings.length ? rings : null}
                    open={opened === p.name}
                    onOpen={() => {
                      setSelected(p.name);
                      setOpened((o) => (o === p.name ? null : p.name));
                    }}
                    current={current === p.name}
                    box={
                      tying === p.name ? (
                        <TieBox
                          expression={setting.kind === 'tied' ? setting.expression : ''}
                          onDone={(expression) => {
                            if (expression !== null) setProperty(p.name, expression);
                            setTying(null);
                            list.current?.focus();
                          }}
                        />
                      ) : undefined
                    }
                  />
                  {mass !== null && <MassScales label={mass} scales={masses.filter((scale) => scale.component === mass)} />}
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <div className="gp-foot">
        <span>
          <span className="gp-kbd">↑</span>
          <span className="gp-kbd">↓</span>move
        </span>
        <span>
          <span className="gp-kbd">0–9</span>type the value
        </span>
        <span>
          <span className="gp-kbd">T</span>tie
        </span>
        <span>
          <span className="gp-kbd">Enter</span>open one per ring
        </span>
      </div>
    </div>
  );
}
