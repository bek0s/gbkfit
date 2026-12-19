// The model of a galaxy, as its sheet shows it (see ui/pieces and
// ui/rows): the galaxy as a whole (its distance and its redshift, rows),
// its mass (under its gravity, a piece each part) and its components (a
// piece each). A piece is a line (its name and type, and folded, what it
// is in a few words) that unfolds, as many as wanted, kept as the page is
// reloaded; a click on its line selects it. An unfolded component is in
// sections in the order of its configuration (its geometry, its traits,
// its light, its physics), each under a quiet caption, of items (its
// parts: e.g. its frame, its velocity) that fold, each a line (its title,
// and folded, what it has in a few words and how many of its numbers a
// fit frees; which are open is remembered), and rows of single settings.
// Every row is on the grid of the sheet: what it is, its value (one
// column for the whole sheet), its unit, how a fit takes it. A problem
// marks where it is, the piece, item or row of its option (see Problems),
// and the counter in the head of the screen lists them.
import { Fragment, useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { useComponentTypes, useLines } from '../../api/queries';
import { asList, choicesOf, isObject, resolve, SchemaField, SchemaForm, withinBounds, type Defs, type Schema } from '../../components/SchemaForm';
import { significant } from '../../components/format';
import { ProblemField } from '../../components/Problems';
import { Close, Tag, TextField } from '../../components/ui/basics';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { AddMenu, FoldAll, PieceHead } from '../../components/ui/pieces';
import { ChoiceBox, NumberInput, Row } from '../../components/ui/rows';
import { useRemembered } from '../../shell/remember';
import type { EditHow, GalaxyDraft } from './draft';
import { DirectionMark, RingMark } from './Marks';
import { freeCount, ParamLine, paramText, type NumbersContext } from './Numbers';
import { asOneOrList, componentName, componentsOf, freshName, getAt, itemText, lineList, lineName, ringRadii, roundStep, setAt, startsWith, type Options, type Path } from './options';
import { unitText } from '../../components/units';
import { ownedBy, settingOf, type Param } from './params';
import { memberOf, propertiesOf, restOf, retyped, startOf, titled, typesOf, type TypeChoice } from './schema';
import { extentOf, familyOfOption, HEAD_OPTIONS, nameBase, optionTitle, partsOfType, referencesOf, ringUnit, settingsOfType, withReferencesRenamed, type ComponentTypes, type PartInfo } from './types';

interface Ctx extends NumbersContext {
  defs: Defs | undefined;
  types: ComponentTypes | undefined;
  project: string;
  set: (path: Path, value: unknown, how?: EditHow) => void;
  // The length of an arcsec at the distance of the galaxy (kpc), if known
  kpcPerArcsec: number | null;
  folds: Folds;
  // What keeps a line where it is in its pane as what is around it opens
  // or closes (see useKeptInPlace)
  keep: (line: HTMLElement) => void;
  // The row open (of a parameter, by its name: its slider, or what sets
  // it), one at a time; what opens a row, or closes it if it is open
  row: string | null;
  onRow: (name: string) => void;
}

// The items of the pieces that are open, by the key of their owner (a
// component, or a part of the mass: see massKey) and the key of the item
// (e.g. 'vptraits'): all folded at first, and kept as the pieces fold and
// unfold, and as the page is reloaded (in this browser, for the galaxy)
interface Folds {
  isOpen: (owner: string, item: string) => boolean;
  set: (owner: string, items: string[], open: boolean) => void;
  rename: (from: string, to: string) => void;
}

// The key of a part of the mass, among the pieces and the folds (apart
// from a component of the same name, whose key is its name)
const massKey = (name: string) => `mass:${name}`;

function useFolds(project: string, galaxy: string): Folds {
  const [open, setOpen] = useRemembered<Record<string, string[]>>(`galaxy-folds:${project}/${galaxy}`, {});
  return {
    isOpen: (owner, item) => open[owner]?.includes(item) ?? false,
    set: (owner, items, on) =>
      setOpen((all) => {
        const others = (all[owner] ?? []).filter((item) => !items.includes(item));
        return { ...all, [owner]: on ? [...others, ...items] : others };
      }),
    rename: (from, to) => setOpen(({ [from]: moved, ...rest }) => (moved ? { ...rest, [to]: moved } : rest)),
  };
}

// An item of a piece that folds (see Folds): whether it is open; what
// opens or folds it, kept where it is (all: every item of its piece, as
// it goes); what opens it (e.g. as something is added to it)
interface Fold {
  open: boolean;
  toggle: (line: HTMLElement, all: boolean) => void;
  show: () => void;
}

// The folds of the items of a piece (by its key), as they are made: each
// item's, which folds or opens it, or (all) every item made before
function foldsOf(ctx: Ctx, owner: string): (item: string) => Fold {
  const items: string[] = [];
  return (item) => {
    items.push(item);
    const open = ctx.folds.isOpen(owner, item);
    return {
      open,
      toggle: (line, all) => {
        ctx.keep(line);
        ctx.folds.set(owner, all ? items : [item], !open);
      },
      show: () => ctx.folds.set(owner, [item], true),
    };
  };
}

// The map of the paths of options as an item of a list is removed: the
// item gone, those after it one place back
export function removedFrom(list: Path, index: number) {
  return (owner: Path): Path | null => {
    if (!startsWith(owner, list) || typeof owner[list.length] !== 'number') return owner;
    const at = owner[list.length] as number;
    if (at === index) return null;
    return at > index ? [...list, at - 1, ...owner.slice(list.length + 1)] : owner;
  };
}

// Every path as it is (an edit that renames what owns parameters, e.g. a
// component renamed, without moving it)
export const inPlace = (owner: Path): Path => owner;

export interface ModelProps {
  draft: GalaxyDraft;
  project: string;
  // The name of the galaxy (what the sheet remembers is its own)
  galaxy: string;
  field: number;
  // The colours of the components and of the parts of the mass (tokens)
  colours: string[];
  massColours: string[];
  // The pieces unfolded, by their keys (a component's name, see massKey),
  // in the order they were; the piece selected
  open: string[];
  onOpen: (change: (open: string[]) => string[]) => void;
  selected: string | null;
  onSelect: (key: string | null) => void;
  isolated: string | null;
  onIsolate: (name: string | null) => void;
}

export function Model({ draft, project, galaxy, field, colours, massColours, open, onOpen, selected, onSelect, isolated, onIsolate }: ModelProps) {
  const types = useComponentTypes().data as ComponentTypes | undefined;
  const options = draft.state?.options ?? {};
  const components = componentsOf(options);
  const mass = asList(options.mass);
  const set = (path: Path, value: unknown, how?: EditHow) => draft.edit((s) => ({ ...s, options: setAt(s.options, path, value) }), how);
  const folds = useFolds(project, galaxy);
  const { room, keep } = useKeptInPlace();
  const [row, setRow] = useState<string | null>(null);
  const ctx: Ctx = {
    draft,
    options,
    params: draft.params,
    field,
    defs: draft.defs,
    types,
    project,
    set,
    kpcPerArcsec: kpcPerArcsecOf(draft),
    folds,
    keep,
    row,
    onRow: (name) => setRow((r) => (r === name ? null : name)),
  };
  // (Escape selects none)
  useEffect(() => {
    if (selected === null) return;
    const key = (event: KeyboardEvent) => event.key === 'Escape' && !(event.target instanceof HTMLInputElement) && onSelect(null);
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [selected, onSelect]);

  // (a piece folded or unfolded by its chevron; selected by its line, and
  // unfolded, or, if it was, folded and selected no longer; kept where it
  // is)
  const fold = (key: string, line: HTMLElement) => {
    keep(line);
    onOpen((o) => (o.includes(key) ? o.filter((k) => k !== key) : [...o, key]));
  };
  const select = (key: string, line: HTMLElement) => {
    keep(line);
    if (selected === key) {
      onSelect(null);
      onOpen((o) => o.filter((k) => k !== key));
      return;
    }
    onSelect(key);
    onOpen((o) => (o.includes(key) ? o : [...o, key]));
  };
  // (what the sheet shows of a piece, as its key is replaced, or gone)
  const rekey = (from: string, to: string | null) => {
    onOpen((o) => o.flatMap((k) => (k !== from ? [k] : to === null ? [] : [to])));
    if (selected === from) onSelect(to);
  };
  // (a piece added or copied: unfolded and selected)
  const show = (key: string) => {
    onOpen((o) => [...o.filter((k) => k !== key), key]);
    onSelect(key);
  };

  const addComponent = (type: string) => {
    // (several components are all named: one without a name is named
    // after its type, and its parameters with it)
    const named = components.map((c, i) => (typeof c.name === 'string' && c.name ? c : { ...c, name: freshName(components.map((o) => o.name), c.type ? nameBase(String(c.type)) : `component${i + 1}`) }));
    const added = { ...startOf(draft.defs, 'component', type), name: freshName(named.map((c) => c.name), nameBase(type)) };
    draft.edit((s) => ({ ...s, options: { ...s.options, components: [...named, added] } }), { moved: inPlace });
    named.forEach((c, i) => {
      if (c === components[i]) return;
      folds.rename(componentName(components[i], i), String(c.name));
      rekey(componentName(components[i], i), String(c.name));
    });
    show(String(added.name));
  };

  const addMass = (type: string) => {
    const refs = referencesOf(draft.defs, 'mass_component', type);
    // (one that follows a component: the first it can follow; else the
    // first)
    const follow = followable(components, type)[0] ?? components[0];
    const extra = Object.fromEntries(Object.entries(refs).filter(([, what]) => what === 'components').map(([key]) => [key, follow ? componentName(follow, components.indexOf(follow)) : undefined]));
    const names = mass.map((m) => m.name);
    const name = freshName(names, typeof extra.component === 'string' && !names.includes(extra.component) ? extra.component : nameBase(type));
    draft.edit((s) => {
      let next = s.options;
      // (mass needs the distance of its galaxy, to turn arcsec into kpc)
      if (next.distance === undefined) next = setAt(next, ['distance'], { type: 'parameter' });
      const item = startOf(draft.defs, 'mass_component', type, [], { ...extra, name });
      return { ...s, options: setAt(next, ['mass'], [...asList(next.mass), item]) };
    });
    show(massKey(name));
  };

  // (grouped by role: of lines, of a continuum, of dust, each with its
  // filter chip; each by its shape, with the tag of its role)
  const componentEntries: MenuEntry[] = [...new Set(Object.values(types ?? {}).map((t) => t.role))].flatMap((role) => {
    const of = Object.entries(types!).filter(([, t]) => t.role === role);
    const title = of[0][1].role_title;
    return [
      { section: title, tone: roleTone(role) },
      ...of.map(([type, t]) => ({ label: t.shape_title, description: titled(draft.defs, 'component', type).description, picture: <RoleTag role={role} title={title} />, onClick: () => addComponent(type) })),
    ];
  });
  const massTypes = typesOf(draft.defs, 'mass_component');
  const componentKeys = components.map((c, i) => componentName(c, i));
  const massKeys = mass.map((m) => massKey(String(m.name ?? '')));
  const foldAll = (what: string, keys: string[]) => (
    <FoldAll
      what={what}
      canUnfold={keys.some((k) => !open.includes(k))}
      canFold={keys.some((k) => open.includes(k))}
      onUnfold={() => onOpen((o) => [...o.filter((k) => !keys.includes(k)), ...keys])}
      onFold={() => onOpen((o) => o.filter((k) => !keys.includes(k)))}
    />
  );
  return (
    <div className="gm">
      <GalaxyBlock ctx={ctx} />

      <section className="sh-block">
        <ProblemField path={['mass']} label="Mass">
          <h3 className="sh-head">
            Mass <span className="sh-count">{mass.length}</span>
            <Gravity ctx={ctx} hasMass={mass.length > 0} />
            <span className="sh-acts">
              {foldAll('part of the mass', massKeys)}
              <AddMenu label="Add a part of the mass" width={320} entries={massTypes.map((t) => ({ label: t.label, description: t.description, onClick: () => addMass(t.value) }))} />
            </span>
          </h3>
        </ProblemField>
        <GravityRows ctx={ctx} />
        {mass.length === 0 ? (
          <p className="sh-note">No mass: the motions are as the traits give them.</p>
        ) : (
          <div className="sh-pieces">
            {mass.map((item, i) => (
              <MassPiece
                key={i}
                ctx={ctx}
                index={i}
                item={item}
                colour={massColours[i]}
                components={components}
                open={open.includes(massKeys[i])}
                selected={selected === massKeys[i]}
                onFold={(line) => fold(massKeys[i], line)}
                onSelect={(line) => select(massKeys[i], line)}
                onRekey={rekey}
              />
            ))}
          </div>
        )}
      </section>

      <section className="sh-block">
        <ProblemField path={['components']} label="Components">
          <h3 className="sh-head">
            Components <span className="sh-count">{components.length}</span>
            <span className="sh-acts">
              {foldAll('component', componentKeys)}
              <AddMenu label="Add a component" width={320} entries={componentEntries} filters />
            </span>
          </h3>
        </ProblemField>
        {components.length === 0 ? (
          <p className="sh-note">No components: nothing emits light.</p>
        ) : (
          <div className="sh-pieces">
            {components.map((component, i) => (
              <ComponentPiece
                key={i}
                ctx={ctx}
                index={i}
                component={component}
                colour={colours[i]}
                open={open.includes(componentKeys[i])}
                selected={selected === componentKeys[i]}
                onFold={(line) => fold(componentKeys[i], line)}
                onSelect={(line) => select(componentKeys[i], line)}
                onRekey={rekey}
                onShow={show}
                isolated={isolated === componentKeys[i]}
                onIsolate={onIsolate}
              />
            ))}
          </div>
        )}
      </section>

      <div ref={room} aria-hidden />
    </div>
  );
}

// The line of a piece or an item that folds or unfolds kept where it is in
// its pane, under the pointer (else a piece above it that folds moves it
// up, and a pane that gets shorter scrolls back): for a moment, the pane
// follows the line, with room under the pieces if it needs it, which goes
// as the pane is scrolled back up
function useKeptInPlace() {
  const room = useRef<HTMLDivElement>(null);
  const shrinking = useRef<(() => void) | null>(null);
  const keep = useCallback((line: HTMLElement) => {
    const pane = scrollParent(line);
    const spacer = room.current;
    if (!pane || !spacer) return;
    const top = line.getBoundingClientRect().top;
    // (longer than what folds takes to be laid out again)
    const end = performance.now() + 400;
    // (the room the pane needs under the pieces to be scrolled so far: what
    // they lack of it; none at its top)
    const roomFor = (scroll: number) => (scroll > 0 ? Math.max(0, scroll + pane.clientHeight - (pane.scrollHeight - spacer.offsetHeight)) : 0);
    const follow = () => {
      const scroll = pane.scrollTop + line.getBoundingClientRect().top - top;
      spacer.style.height = `${roomFor(scroll)}px`;
      pane.scrollTop = scroll;
      if (performance.now() < end) requestAnimationFrame(follow);
      else pane.style.overflowAnchor = '';
    };
    // (the browser's own anchoring of the scroll would fight it)
    pane.style.overflowAnchor = 'none';
    // (room at once, before what folds is laid out again, as much as all
    // that could fold: else the pane, shorter than its scroll, is scrolled
    // back for a frame, and what is under the pointer flashes; the first
    // follow, before the frame is painted, leaves only the room needed)
    spacer.style.height = `${spacer.offsetHeight + pane.scrollHeight}px`;
    requestAnimationFrame(follow);
    if (shrinking.current) pane.removeEventListener('scroll', shrinking.current);
    const shrink = () => {
      if (performance.now() < end) return;
      const next = Math.min(spacer.offsetHeight, roomFor(pane.scrollTop));
      spacer.style.height = `${next}px`;
      if (next === 0) pane.removeEventListener('scroll', shrink);
    };
    shrinking.current = shrink;
    pane.addEventListener('scroll', shrink);
  }, []);
  return { room, keep };
}

// The nearest ancestor of an element that scrolls
function scrollParent(element: HTMLElement): HTMLElement | null {
  for (let at = element.parentElement; at; at = at.parentElement) {
    const { overflowY } = getComputedStyle(at);
    if (overflowY === 'auto' || overflowY === 'scroll') return at;
  }
  return null;
}

// The length of an arcsec at the distance of a galaxy (kpc): of its
// parameter of distance in Mpc (D times pi / 648000 Mpc, in kpc), if it has
// one with a value, else as the library gives it (e.g. of a distance from
// the redshift)
export function kpcPerArcsecOf(draft: GalaxyDraft): number | null {
  const param = draft.params.find((p) => p.owner.length === 1 && p.owner[0] === 'distance');
  if (!param) return draft.kpcPerArcsec;
  if (param.unit !== 'Mpc') return null;
  const setting = settingOf(draft.state?.properties ?? {}, param);
  const mpc = setting.kind === 'fixed' || setting.kind === 'free' ? setting.values[0] : undefined;
  return typeof mpc === 'number' && mpc > 0 ? (mpc * 1000 * Math.PI) / 648000 : null;
}

// ---------------------------------------------------------------------
// The galaxy as a whole

// The menu of the types of a family (e.g. of the distance), the current
// marked; a first choice of none, if given
function typeEntries(defs: Defs | undefined, family: string, current: string, onChange: (type: string) => void, none?: string): MenuEntry[] {
  return [
    ...(none ? [{ label: none, current: current === '', onClick: () => onChange('') }] : []),
    ...typesOf(defs, family).map((t) => ({ label: t.label, description: t.description, current: t.value === current, onClick: () => t.value !== current && onChange(t.value) })),
  ];
}

// The galaxy as a whole: its distance (its kind a menu, at its title; of
// a parameter, its row, else where it comes from in a box; the length of
// an arcsec there under its title) and its redshift
function GalaxyBlock({ ctx }: { ctx: Ctx }) {
  const { defs, options, params, set } = ctx;
  const distance = isObject(options.distance) ? options.distance : null;
  const distanceParam = params.find((p) => p.owner.length === 1 && p.owner[0] === 'distance');
  const distanceType = String(distance?.type ?? '');
  const z = typeof options.redshift === 'number' ? options.redshift : undefined;
  // (of the bounds of the library: e.g. blueshifts, above -1)
  const redshift = ((defs?.Galaxy as Schema | undefined)?.properties as Record<string, Schema> | undefined)?.redshift;
  const redshiftValid = (v: number) => withinBounds(v, redshift ? ((redshift.anyOf as Schema[] | undefined) ?? [redshift]).filter((b) => b.type === 'number') : []);
  const scale = ctx.kpcPerArcsec === null ? undefined : `1″ = ${significant(ctx.kpcPerArcsec * 1000, 3)} pc`;
  const kind = (
    <DropMenu
      label="The distance of the galaxy"
      width={300}
      entries={typeEntries(defs, 'distance', distanceType, (type) => set(['distance'], type === '' ? undefined : retyped(defs, 'distance', distance, type)), 'None')}
      target={
        <button type="button" className="gm-title-menu" title="The distance of the galaxy: click to change its kind">
          Distance
        </button>
      }
    />
  );
  return (
    <section className="sh-block">
      {/* (the home of the problems of no other place) */}
      <ProblemField path={[]} label="Galaxy">
        <h3 className="sh-head">Galaxy</h3>
      </ProblemField>
      <div className="sh-rows">
        <ProblemField path={['distance']} label="Distance">
        {distance && distanceParam ? (
          <ParamLine
            ctx={ctx}
            param={distanceParam}
            rings={null}
            title={kind}
            note={scale}
            open={ctx.row === distanceParam.name}
            onOpen={() => ctx.onRow(distanceParam.name)}
          />
        ) : distance ? (
          <Row
            title={kind}
            sub={scale}
            wide
            box={<span className="sh-num ob-ro fx-ro">{titled(defs, 'distance', distanceType).label.toLowerCase()}</span>}
          />
        ) : (
          <Row title={kind} sub="none: angles only" />
        )}
        </ProblemField>
        <ProblemField path={['redshift']} label="Redshift">
          <Row
            title="Redshift"
            titleProps={{ title: 'The redshift of the galaxy: of its lines, and the dimming of its light' }}
            box={<NumberInput value={z} label="The redshift of the galaxy" placeholder="0" valid={redshiftValid} onChange={(v) => set(['redshift'], v !== 0 ? v : undefined)} onClear={() => set(['redshift'], undefined)} />}
          />
        </ProblemField>
      </div>
    </section>
  );
}

// The gravity of the galaxy, in the head of its mass (how its mass moves
// what it holds): its kind, a menu (faint, of a galaxy of no mass yet)
function Gravity({ ctx, hasMass }: { ctx: Ctx; hasMass: boolean }) {
  const { defs, options, set } = ctx;
  const gravity = isObject(options.gravity) ? options.gravity : null;
  const gravityType = String(gravity?.type ?? 'newton');
  return (
    <DropMenu
      label="The gravity of the galaxy"
      width={300}
      entries={typeEntries(defs, 'gravity', gravityType, (type) => set(['gravity'], type === 'newton' ? undefined : retyped(defs, 'gravity', gravity, type)))}
      target={
        <button type="button" className="gm-gravity" data-idle={!hasMass || undefined} title={hasMass ? 'The gravity of the mass' : 'The gravity of the mass (it has none yet)'}>
          {titled(defs, 'gravity', gravityType).label}
        </button>
      }
    />
  );
}

// The parameters and the options of the gravity (Newton's has none), rows
// under the head of the mass
function GravityRows({ ctx }: { ctx: Ctx }) {
  const { defs, options, params } = ctx;
  const gravity = isObject(options.gravity) ? options.gravity : null;
  if (!gravity) return null;
  const keys = Object.keys(propertiesOfType(defs, gravity.type, 'gravity')).filter((key) => key !== 'type');
  return (
    <ProblemField path={['gravity']} label="Gravity" className="sh-rows">
      <ParamRows ctx={ctx} owned={ownedBy(params, ['gravity'])} rings={null} />
      <OtherOptions ctx={ctx} owner={gravity} family="gravity" base={['gravity']} keys={keys} />
    </ProblemField>
  );
}

// ---------------------------------------------------------------------
// A component

function ComponentPiece({
  ctx,
  index,
  component,
  colour,
  open,
  selected,
  onFold,
  onSelect,
  onRekey,
  onShow,
  isolated,
  onIsolate,
}: {
  ctx: Ctx;
  index: number;
  component: Options;
  colour: string;
  open: boolean;
  selected: boolean;
  onFold: (line: HTMLElement) => void;
  onSelect: (line: HTMLElement) => void;
  // (what the sheet does as a piece is renamed or removed, or copied)
  onRekey: (from: string, to: string | null) => void;
  onShow: (key: string) => void;
  isolated: boolean;
  onIsolate: (name: string | null) => void;
}) {
  const { defs, types, draft, options, params, set } = ctx;
  const base: Path = ['components', index];
  const components = componentsOf(options);
  const name = componentName(component, index);
  const parts = partsOfType(defs, types, component.type);
  const radii = ringRadii(component.rnodes);

  // (what refers to it by name, e.g. the mass that follows it, with it;
  // its open items, and what the sheet shows of it)
  const rename = (to: string) => {
    if (components.some((c, i) => i !== index && c.name === to)) return;
    const old = component.name;
    ctx.folds.rename(name, to);
    onRekey(name, to);
    if (isolated) onIsolate(to);
    draft.edit(
      (s) => {
        const named = setAt(s.options, [...base, 'name'], to);
        return { ...s, options: typeof old === 'string' ? withReferencesRenamed(defs, named, 'components', old, to) : named };
      },
      { moved: inPlace },
    );
  };
  const duplicate = () => {
    // (two components need names: one without a name is named after its
    // type, as one is added, and its parameters, of no prefix, with it)
    const named = typeof component.name === 'string' && component.name ? component.name : null;
    const ownName = named ?? freshName(components.map((c) => c.name), component.type ? nameBase(String(component.type)) : `component${index + 1}`);
    const prefix = named ? `${named}_` : '';
    const copyName = freshName([...components.map((c) => c.name), ownName], `${ownName}_copy`);
    if (!named) {
      ctx.folds.rename(name, ownName);
      onRekey(name, ownName);
    }
    draft.edit(
      (s) => {
        const list = componentsOf(s.options);
        // (its values too: the parameters of the copy are named after it)
        const properties = { ...s.properties };
        for (const p of ownedBy(params, base)) {
          if (p.name.startsWith(prefix) && p.name in s.properties) properties[`${copyName}_${p.name.slice(prefix.length)}`] = s.properties[p.name];
        }
        const own = { ...list[index], name: ownName };
        return { options: { ...s.options, components: [...list.slice(0, index), own, { ...structuredClone(component), name: copyName }, ...list.slice(index + 1)] }, properties };
      },
      // (those after it, a place on)
      { moved: (owner) => (owner[0] === 'components' && typeof owner[1] === 'number' && owner[1] > index ? ['components', owner[1] + 1, ...owner.slice(2)] : owner) },
    );
    onShow(copyName);
  };
  // (its role: of lines, of a continuum, or dust, see RoleTag)
  const role = ctx.types?.[String(component.type)];
  const remove = () => {
    if (isolated) onIsolate(null);
    set(base, undefined, { moved: removedFrom(['components'], index) });
    onRekey(name, null);
  };
  return (
    <div className="sh-piece" data-open={open || undefined} data-selected={selected || undefined} style={{ ['--piece' as string]: `var(--${colour})` }}>
      <ProblemField path={base} label={name}>
      <PieceHead
        kind="component"
        name={name}
        // (its shape, and its role in its tag: e.g. 'Thin disk' 'lines')
        type={role?.shape_title ?? titled(defs, 'component', String(component.type)).label}
        tag={role && <RoleTag role={role.role} title={role.role_title} />}
        summary={glanceOf(ctx, component, parts)}
        badge={extentOf(component, radii)}
        open={open}
        selected={selected}
        onFold={onFold}
        onSelect={onSelect}
        onRename={rename}
        menu={[
          { label: isolated ? 'Show all in the views' : 'Show it alone in the views', onClick: () => onIsolate(isolated ? null : name) },
          { label: 'Duplicate', onClick: duplicate },
          { label: 'Remove', onClick: remove },
        ]}
        menuTitle="Rename, show alone, duplicate, remove"
      />
      </ProblemField>
      {open && (
        <div className="sh-piece-body">
          <ComponentBody ctx={ctx} index={index} component={component} parts={parts} rings={radii.length ? radii : null} />
        </div>
      )}
    </div>
  );
}

// A component in a few words: its parts, each its title and its items'
// types (a height after its trait, a direction after its speed), and the
// lines it emits
function glanceOf(ctx: Ctx, component: Options, parts: PartInfo[]): ReactNode {
  const { defs } = ctx;
  // (its lines or bands first, and whether it absorbs its lines: its role
  // is the tag of its line, see RoleTag)
  const names = lineList(component.lines ?? component.bands).map(lineName);
  const own = [...names, ...(isObject(component.self_absorption) ? ['self-absorbing'] : [])];
  const words: ReactNode[] = own.length > 0 ? [<span key="role">{own.join(' ')}</span>] : [];
  for (const part of parts) {
    const value = component[part.option];
    if (value === undefined || value === null || part.family === null) continue;
    const items = asList(value);
    if (items.length === 0) continue;
    const heights = part.heights ? (Array.isArray(component[part.heights.option]) ? (component[part.heights.option] as unknown[]) : [component[part.heights.option]]) : [];
    const text = items.map((item, i) => {
      const height = heights.length === 1 ? (i === items.length - 1 ? heights[0] : undefined) : heights[i];
      return (
        <span key={i}>
          {i > 0 && ' + '}
          {titled(defs, part.family!, String(item.type)).label.toLowerCase()}
          {typeof item.direction === 'string' && (
            <span className="gm-dir">
              <DirectionMark direction={item.direction} />
              {item.direction}
            </span>
          )}
          {isObject(height) && ` × ${titled(defs, part.heights!.family!, String(height.type)).label.toLowerCase()}`}
        </span>
      );
    });
    words.push(
      <span key={part.option}>
        {words.length > 0 && ' · '}
        <span className="gm-pw">{part.title.toLowerCase()} </span>
        {text}
      </span>,
    );
  }
  return words;
}

// ---------------------------------------------------------------------
// An unfolded component: sections in the order of its configuration (its
// geometry, its traits, its light, its physics), each under its caption,
// of items (a part, with its keys in the configuration and what adds to
// it, its rows under it) and rows of single settings

type Section = 'geometry' | 'traits' | 'light' | 'physics';
const SECTIONS: { key: Section; title: string }[] = [
  { key: 'geometry', title: 'Geometry' },
  { key: 'traits', title: 'Traits' },
  { key: 'light', title: 'Light' },
  { key: 'physics', title: 'Physics' },
];

// The options of the rings of a component (or its shells, or the nodes of
// the traits of a spheroid), shown with them: their width and
// interpolation, the sides of a cone, and a centre and an orientation per
// ring (the switches of the lines of its frame, if it has them)
const RING_OPTIONS = ['tilted', 'loose', 'sides', 'interp', 'rstep'];
// The extent of a spheroid, at the top of its geometry
const EXTENT_OPTIONS = ['rmax'];
// The options and the parts of the motion of a component (of the orbits
// of a spheroid, the velocity ellipsoid of a Jeans one; the kinematics of
// a point), with the parameters of its motion
const MOTION_OPTIONS = ['alignment', 'norbits', 'turns', 'seed', 'tolerance'];
const MOTION_PARTS = ['anisotropy', 'kinematics'];
// The parts of the light of a component (of its role: its lines or
// bands, its self-absorption, the extinction law of its dust), its
// setting in the light (the unit of its light), and the parts of its
// physics (single settings of how it holds itself up and what it is made
// of)
const LIGHT_PARTS = ['lines', 'bands', 'self_absorption', 'law'];
const LIGHT_OPTIONS = ['unit'];
const PHYSICS_PARTS = ['pressure_support', 'clouds', 'rhtraits', 'equilibrium'];
// The parameters of a component that place it (see its frame): its
// centre (and the depth of a point), systemic velocity, orientation and
// the wall of a cone
const FRAME_PARAMS = ['xpos', 'ypos', 'depth', 'vsys', 'posa', 'incl', 'wall'];
// The lines of the frame, each with the option that gives it a value per
// ring: its centre (and systemic velocity), and its orientation
const FRAME_LINES = [
  { title: 'Centre', keys: ['xpos', 'ypos', 'depth', 'vsys'], option: 'loose' },
  { title: 'Orientation', keys: ['posa', 'incl'], option: 'tilted' },
];

// Whether a parameter is of a key of its component (e.g. 'disk_posa', of
// 'posa')
function isOfKey(param: Param, key: string): boolean {
  return param.name === key || param.name.endsWith(`_${key}`);
}

// The section of a part: its lists of traits in the traits, its light in
// the light, its pressure support, clouds and vertical equilibrium (the
// heights of a thin disk, the dispersion of a thick one) in the physics;
// the others (its rings, the profile and shape
// of a spheroid) in the geometry
function sectionOf(part: PartInfo): Section {
  if (LIGHT_PARTS.includes(part.option)) return 'light';
  if (PHYSICS_PARTS.includes(part.option)) return 'physics';
  if (part.family !== null && part.many) return 'traits';
  return 'geometry';
}

// The title of a part under its section: its own, unless it is that of
// the section (e.g. the light of a component, 'Emission' in Light)
function subtitleOf(part: PartInfo, section: Section): string {
  const title = SECTIONS.find((s) => s.key === section)!.title;
  return part.title.toLowerCase() === title.toLowerCase() ? part.option.charAt(0).toUpperCase() + part.option.slice(1) : part.title;
}

// The keys of a part in the configuration, as the line of its item shows
// them unfolded; none if they only say its title again (e.g. 'opacity',
// or 'equilibrium' of 'Equilibrium dispersion')
function keysOf(title: string, keys: string[]): string | null {
  const plain = (text: string) => ` ${text.toLowerCase().replace(/_/g, ' ')} `;
  return keys.length === 1 && plain(title).includes(plain(keys[0])) ? null : keys.join(' · ');
}

// What a setting is, for its tooltip: its description, and its key in the
// configuration
function about(description: unknown, key: string): string {
  return typeof description === 'string' ? `${description} (${key})` : key;
}

// An item of a piece: its line (its chevron and title; folded, what it
// has in a few words, unfolded, its keys; how many of its numbers a fit
// frees), which folds or unfolds it; unfolded, its rows under it, and at
// their foot what adds to it. Its line is the home of the problems of its
// option (its path), if it has one.
function Group({
  title,
  keys,
  description,
  add,
  path,
  fold,
  summary,
  free = 0,
  children,
}: {
  title: string;
  keys?: string | null;
  description?: string;
  add?: ReactNode;
  path?: Path;
  fold: Fold;
  summary: ReactNode;
  free?: number;
  children: ReactNode;
}) {
  const head = (
    <button type="button" className="gm-item-head" aria-expanded={fold.open} title={`${fold.open ? 'Fold' : 'Unfold'} it (Alt: every item)`} onClick={(event) => fold.toggle(event.currentTarget, event.altKey)}>
      <svg className="sh-chev" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M6 4l4 4-4 4" />
      </svg>
      <b title={description}>{title}</b>
      <span className="gm-item-sum">{fold.open ? keys : summary}</span>
      <span className="gm-free">{free > 0 && `${free} free`}</span>
    </button>
  );
  return (
    <div className="gm-item" data-open={fold.open || undefined}>
      {path ? (
        <ProblemField path={path} label={title}>
          {head}
        </ProblemField>
      ) : (
        head
      )}
      {fold.open && (
        <div className="gm-item-body">
          {children}
          {add && <div className="gm-adds">{add}</div>}
        </div>
      )}
    </div>
  );
}

// Parameters of a part, a row each (see ParamLine)
function ParamRows({ ctx, owned, rings, limit }: { ctx: Ctx; owned: Param[]; rings: number[] | null; limit?: number }) {
  return (
    <>
      {owned.map((param) => (
        <ParamLine key={param.name} ctx={ctx} param={param} rings={rings} limit={limit} open={ctx.row === param.name} onOpen={() => ctx.onRow(param.name)} />
      ))}
    </>
  );
}

function ComponentBody({ ctx, index, component, parts, rings }: { ctx: Ctx; index: number; component: Options; parts: PartInfo[]; rings: number[] | null }) {
  const { defs, types, params } = ctx;
  const base: Path = ['components', index];
  const settings = settingsOfType(defs, types, component.type);
  const has = (part: PartInfo) => {
    const value = component[part.option];
    return value !== undefined && value !== null && !(Array.isArray(value) && value.length === 0);
  };
  // (its own parameters: those that place it, its frame; of a spheroid
  // that moves by the Jeans equations or orbits, the others those of its
  // motion; of others, those of its light, e.g. the flux of a point)
  const own = ownedBy(params, base, true);
  const placing = (p: Param) => FRAME_PARAMS.some((key) => isOfKey(p, key));
  const shape = types?.[String(component.type)]?.shape;
  const moves = shape === 'jeans_spheroid' || shape === 'orbit_spheroid';
  const frame = own.filter(placing);
  const motion = moves ? own.filter((p) => !placing(p)) : [];
  const shining = moves ? [] : own.filter((p) => !placing(p));
  // (its settings, each where it acts; the others with its frame)
  const pick = (keys: string[]) => keys.filter((key) => settings.includes(key));
  const ringOptions = pick(RING_OPTIONS);
  const extent = pick(EXTENT_OPTIONS);
  const motionOptions = pick(MOTION_OPTIONS);
  const motionParts = parts.filter((part) => MOTION_PARTS.includes(part.option));
  const lightOptions = pick(LIGHT_OPTIONS);
  const placed = new Set([...ringOptions, ...extent, ...motionOptions, ...lightOptions, 'rnodes', 'fluid']);
  const others = settings.filter((key) => !placed.has(key));
  // (a value per ring of its centre or its orientation: a switch of the
  // line of its frame that has them, not an option of its rings)
  const switches = FRAME_LINES.filter((line) => ringOptions.includes(line.option) && frame.some((p) => line.keys.some((key) => isOfKey(p, key)))).map((line) => line.option);
  const ringLines = ringOptions.filter((key) => !switches.includes(key));
  const foldOf = foldsOf(ctx, componentName(component, index));
  // (the section of its light; of dust, its dust, which emits none)
  const dust = types?.[String(component.type)]?.role === 'dust';
  const sectionTitle = (s: { key: Section; title: string }) => (s.key === 'light' && dust ? 'Dust' : s.title);

  const groups: Record<Section, ReactNode[]> = { geometry: [], traits: [], light: [], physics: [] };
  const feet: Record<Section, ReactNode[]> = { geometry: [], traits: [], light: [], physics: [] };
  const nodesPart = parts.find((p) => p.def === 'Nodes');
  if (nodesPart) groups.geometry.push(<RingsGroup key="rings" ctx={ctx} component={component} base={base} option={nodesPart.option} title={nodesPart.title} keys={ringLines} fold={foldOf(nodesPart.option)} />);
  for (const key of extent) {
    groups.geometry.push(<OptionLine key={key} ctx={ctx} owner={component} base={base} option={key} note={typeof component[key] === 'number' && ctx.kpcPerArcsec !== null && `${significant(component[key] * ctx.kpcPerArcsec, 3)} kpc`} />);
  }
  if (frame.length > 0) {
    groups.geometry.push(
      <Group
        key="frame"
        title="Frame"
        description="Its centre, orientation and systemic velocity, and its other parameters of its own"
        fold={foldOf('frame')}
        summary={frame.map((p) => paramText(ctx, p)).join(' · ')}
        free={freeCount(ctx, frame)}
      >
        <FrameLines ctx={ctx} component={component} base={base} params={frame} rings={rings} switches={switches} />
      </Group>,
    );
  }
  // (the nodes of a spheroid: a setting, not a part, which its profile
  // and its traits take; the library says when nothing takes them)
  if (!nodesPart && settings.includes('rnodes')) {
    groups.geometry.push(<RingsGroup key="nodes" ctx={ctx} component={component} base={base} option="rnodes" title={optionTitle(defs, 'component', component.type, 'rnodes')} keys={ringLines} fold={foldOf('rnodes')} />);
  }
  if (motion.length > 0 || motionOptions.length > 0 || motionParts.length > 0) {
    // (its parts, e.g. the kinematics of a point, each with its
    // parameters)
    const partParams = motionParts.flatMap((part) => ownedBy(params, [...base, part.option]));
    groups.physics.push(
      <Group
        key="motion"
        title="Motion"
        description="How it moves (e.g. by the Jeans equations): the parameters and the options of its motion"
        fold={foldOf('motion')}
        summary={[
          ...motionParts.filter(has).map((part) => itemText(component[part.option])),
          ...[...partParams, ...motion].map((p) => paramText(ctx, p)),
          ...motionOptions.filter((key) => component[key] !== undefined).map((key) => optionText(component, key)),
        ].join(' · ')}
        free={freeCount(ctx, [...partParams, ...motion])}
      >
        {motionParts.map((part) => (
          <SingleLine key={part.option} ctx={ctx} part={part} path={[...base, part.option]} rings={rings} />
        ))}
        <ParamRows ctx={ctx} owned={motion} rings={rings} />
        {motionOptions.map((key) => (
          <OptionLine key={key} ctx={ctx} owner={component} base={base} option={key} />
        ))}
      </Group>,
    );
  }
  for (const part of parts) {
    if (part === nodesPart || motionParts.includes(part)) continue;
    const section = sectionOf(part);
    const title = subtitleOf(part, section);
    const path = [...base, part.option];
    // (added, it opens)
    const shown = () => ctx.folds.set(componentName(component, index), [part.option], true);
    if (section === 'traits') {
      if (has(part) || !part.optional) groups.traits.push(<TraitGroup key={part.option} ctx={ctx} part={part} base={base} rings={rings} fold={foldOf(part.option)} />);
      else {
        feet.traits.push(
          <AddPart key={part.option} ctx={ctx} part={part} base={base} onAdded={shown}>
            + {title.toLowerCase()}
          </AddPart>,
        );
      }
    } else if (part.option === 'lines' || part.option === 'bands') {
      // (its lines or bands, the ratios of their fluxes under them, and
      // the unit of its light)
      const box =
        part.option === 'lines' ? (
          <LinesLine lines={component.lines} onChange={(next) => ctx.set(path, next)} />
        ) : (
          <BandsLine bands={component.bands} onChange={(next) => ctx.set(path, next)} />
        );
      groups.light.push(
        <Fragment key={part.option}>
          <Row title={part.title} wideBox box={box} />
          <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} />
          {lightOptions.map((key) => (
            <TextLine key={key} ctx={ctx} owner={component} base={base} option={key} placeholder="of the data" />
          ))}
        </Fragment>,
      );
    } else if (part.option === 'self_absorption') {
      if (has(part)) groups.light.push(<SelfAbsorptionGroup key="self_absorption" ctx={ctx} part={part} parts={parts} base={base} component={component} rings={rings} foldOf={foldOf} />);
      else {
        feet.light.push(
          <AddPart key="self_absorption" ctx={ctx} part={part} base={base} onAdded={shown}>
            + {title.toLowerCase()}
          </AddPart>,
        );
      }
    } else if (section === 'geometry') {
      // (the profile and shape of a spheroid)
      const removable = part.optional && has(part);
      groups[section].push(
        <Group
          key={part.option}
          title={title}
          keys={keysOf(title, [part.option])}
          description={part.description}
          path={path}
          add={has(part) ? undefined : <AddPart ctx={ctx} part={part} base={base} onAdded={shown} />}
          fold={foldOf(part.option)}
          summary={itemText(component[part.option])}
          free={freeCount(ctx, ownedBy(params, path))}
        >
          {part.family !== null && has(part) && <OneItem ctx={ctx} part={part} path={path} rings={rings} onRemove={removable ? () => ctx.set(path, undefined) : undefined} />}
          {part.family === null && has(part) && <ObjectItem ctx={ctx} part={part} path={path} onRemove={removable ? () => ctx.set(path, undefined) : undefined} />}
          {!has(part) && <Row title={title} sub="none" />}
        </Group>,
      );
    } else groups[section].push(<SingleLine key={part.option} ctx={ctx} part={part} path={path} rings={rings} />);
  }
  if (shining.length > 0) groups.light.unshift(<ParamRows key="own" ctx={ctx} owned={shining} rings={rings} />);
  if (settings.includes('fluid')) groups.physics.push(<FluidLine key="fluid" ctx={ctx} component={component} base={base} />);
  if (others.length > 0) {
    groups.geometry.push(
      <Group key="others" title="Options" keys={others.join(' · ')} fold={foldOf('others')} summary={others.filter((key) => component[key] !== undefined).map((key) => optionText(component, key)).join(' · ') || 'as by default'}>
        <OtherOptions ctx={ctx} owner={component} base={base} keys={others} />
      </Group>,
    );
  }

  return (
    <>
      {SECTIONS.filter((s) => groups[s.key].length > 0 || feet[s.key].length > 0).map((s) => (
        <section key={s.key} className="gm-sec" aria-label={sectionTitle(s)}>
          <div className="gm-cap">{sectionTitle(s)}</div>
          {groups[s.key]}
          {feet[s.key].length > 0 && <div className="gm-adds">{feet[s.key]}</div>}
        </section>
      ))}
    </>
  );
}

// An option of a component in a few words: its key and its value
function optionText(component: Options, key: string): string {
  const value = component[key];
  return `${key} ${isObject(value) || Array.isArray(value) ? JSON.stringify(value) : String(value)}`;
}

// The rings of a component (or its shells, or the nodes of a spheroid,
// radii on its midplane): an item of how many, to what radius, which
// unfolds into
// how they are given, and a row for each of their options. Nodes a
// component can be without (a spheroid's: by default, 0 and its largest
// radius) can be added and removed.
function RingsGroup({ ctx, component, base, option, title, keys, fold }: { ctx: Ctx; component: Options; base: Path; option: string; title: string; keys: string[]; fold: Fold }) {
  const { defs, set } = ctx;
  const path = [...base, option];
  const value = component[option];
  const given = value !== undefined && value !== null;
  const required = !!defs && propertiesOf(memberOf(defs, 'component', component.type), defs).required.includes(option);
  const unset = 'at 0 and its largest radius';
  // (added: to the largest radius of the component, in a few)
  const start = () => {
    set(path, { max: typeof component.rmax === 'number' ? component.rmax : 10, len: 5 });
    fold.show();
  };
  return (
    <Group
      title={title}
      keys={option}
      path={path}
      fold={fold}
      summary={given ? ringsText(component, value) : unset}
      add={
        !given && !required ? (
          <button type="button" className="gm-plus" onClick={start}>
            + add
          </button>
        ) : undefined
      }
    >
      {given ? (
        <RingsRows ctx={ctx} unit={ringUnit(component)} value={value} onChange={(next) => set(path, next)} onRemove={required ? undefined : () => set(path, undefined)} />
      ) : (
        <Row title="Radii" sub={unset} />
      )}
      {keys.map((key) => (
        <OptionLine key={key} ctx={ctx} owner={component} base={base} option={key} />
      ))}
    </Group>
  );
}

// The frame of a component (its own parameters: those that place it, and
// others of its own, e.g. the flux of a point): its centre and its
// orientation, each under a subtitle with the switch of a value per ring
// if it has one, and its others after them
function FrameLines({ ctx, component, base, params, rings, switches }: { ctx: Ctx; component: Options; base: Path; params: Param[]; rings: number[] | null; switches: string[] }) {
  // (in the order of their keys, e.g. xpos, ypos, vsys)
  const lines = FRAME_LINES.map((line) => ({ ...line, params: line.keys.flatMap((key) => params.filter((p) => isOfKey(p, key))) }));
  const rest = params.filter((p) => !lines.some((line) => line.params.includes(p)));
  return (
    <>
      {lines
        .filter((line) => line.params.length > 0)
        .map((line) => (
          <Fragment key={line.title}>
            <div className="gm-sub">
              {line.title}
              {switches.includes(line.option) && <RingSwitch ctx={ctx} component={component} base={base} option={line.option} />}
            </div>
            <ParamRows ctx={ctx} owned={line.params} rings={rings} />
          </Fragment>
        ))}
      <ParamRows ctx={ctx} owned={rest} rings={rings} />
    </>
  );
}

// The switch of a value per ring of what a line of the frame holds (of
// its centre, loose; of its orientation, tilted)
function RingSwitch({ ctx, component, base, option }: { ctx: Ctx; component: Options; base: Path; option: string }) {
  const node = propertiesOfType(ctx.defs, component.type)[option] ?? {};
  const fallback = node.default === true;
  const on = (component[option] ?? fallback) === true;
  const title = typeof node.title === 'string' ? node.title : option;
  return (
    <button type="button" className="gm-rs" aria-pressed={on} title={`${title} (${option})`} onClick={() => ctx.set([...base, option], !on === fallback ? undefined : !on, { moved: inPlace })}>
      <RingMark />
      per ring
    </button>
  );
}

// Options of an item (e.g. of a component, of the gravity) that no part
// takes (e.g. the file of particles): a row each those that can be, the
// others as a form
function OtherOptions({ ctx, owner, family = 'component', base, keys }: { ctx: Ctx; owner: Options; family?: string; base: Path; keys: string[] }) {
  const { defs, set, project } = ctx;
  const properties = propertiesOfType(defs, owner.type, family);
  const simple = keys.filter((key) => lineable(properties[key] ?? {}));
  const rest = keys.filter((key) => !simple.includes(key));
  const node = rest.length > 0 ? restOf(defs, memberOf(defs, family, owner.type), new Set(Object.keys(properties).filter((key) => !rest.includes(key)))) : null;
  return (
    <>
      {simple.map((key) => (
        <OptionLine key={key} ctx={ctx} owner={owner} family={family} base={base} option={key} />
      ))}
      {node && defs && (
        <div className="gm-form">
          <SchemaForm
            defs={defs}
            node={node}
            project={project}
            value={Object.fromEntries(rest.filter((key) => owner[key] !== undefined).map((key) => [key, owner[key]]))}
            onChange={(next) => set(base, { ...omitKeys(owner, new Set(rest)), ...next }, { moved: inPlace })}
          />
        </div>
      )}
    </>
  );
}

// Whether an option can be set in a row of its own (see OptionLine): a
// yes or no, a choice of a few, a name, a short text, or a number
function lineable(node: Schema): boolean {
  if (node.type === 'boolean' || choicesOf(node) || typeof node.references === 'string' || isText(node)) return true;
  const branches = ((node.anyOf as Schema[] | undefined) ?? [node]).filter((b) => b.type !== 'null');
  return branches.length === 1 && (branches[0].type === 'number' || branches[0].type === 'integer');
}

// A part a component does not have, to add (by its "+ ..." or what is
// given): of one type, added at once; else its types to choose from
function AddPart({ ctx, part, base, onAdded, children }: { ctx: Ctx; part: PartInfo; base: Path; onAdded?: () => void; children?: ReactNode }) {
  const { defs } = ctx;
  const path = [...base, part.option];
  const label = children ?? '+ add';
  const title = about(part.description, part.option);
  const set = (value: unknown) => {
    ctx.set(path, value);
    onAdded?.();
  };
  if (part.family === null) {
    const start = part.def && defs?.[part.def] ? startOfDef(defs[part.def]) : {};
    return (
      <button type="button" className="gm-plus" title={title} onClick={() => set(start)}>
        {label}
      </button>
    );
  }
  const types = typesOf(defs, part.family, part.types);
  const add = (type: string) => set(withDirection(startOf(defs, part.family!, type), part));
  if (types.length === 1) {
    return (
      <button type="button" className="gm-plus" title={title} onClick={() => add(types[0].value)}>
        {label}
      </button>
    );
  }
  return (
    <DropMenu
      label={`Add ${part.title.toLowerCase()}`}
      width={300}
      entries={types.map((t) => ({ label: t.label, description: t.description, onClick: () => add(t.value) }))}
      target={
        <button type="button" className="gm-plus" title={title}>
          {label}
        </button>
      }
    />
  );
}

// The start of options of their own (e.g. the clouds of a disk): their
// example (see the library's start_config)
function startOfDef(def: Schema): Options {
  const example = (def.examples as unknown[] | undefined)?.[0];
  return isObject(example) ? example : {};
}

// A new trait along a direction the component takes (its start's, if it
// takes it; else the first)
function withDirection(item: Options, part: PartInfo): Options {
  if (!part.directions || typeof item.direction !== 'string' || part.directions.includes(item.direction)) return item;
  return { ...item, direction: part.directions[0] };
}

// The options of a type of a family (by default, of components), by key
function propertiesOfType(defs: Defs | undefined, type: unknown, family = 'component'): Record<string, Schema> {
  const member = memberOf(defs, family, type);
  return (member?.properties ?? {}) as Record<string, Schema>;
}

// ---------------------------------------------------------------------
// A part of a component

// An option of a component (or of what else of a family is given, e.g. a
// part of the mass), a row of its own: its title, and in its box its value
// as its schema has it: a yes or no, a choice of a few, or a number (in
// its unit; its default, or "auto" if it can be none, when not given);
// under its title, a note given. An option set to its default is left out
// of the configuration.
function OptionLine({ ctx, owner, family = 'component', base, option, note }: { ctx: Ctx; owner: Options; family?: string; base: Path; option: string; note?: ReactNode }) {
  const node = propertiesOfType(ctx.defs, owner.type, family)[option] ?? {};
  return <OptionRow node={node} option={option} path={[...base, option]} value={owner[option]} note={note} names={namesOf(ctx.options)} onChange={(next) => ctx.set([...base, option], next, { moved: inPlace })} />;
}

// An option as a row (see OptionLine), of its node of the schema, its path
// (the home of its problems) and its value, the names of the galaxy that it
// can give (see namesOf), and what sets it (undefined: left out, at its
// default)
function OptionRow({ node, option, path, value, note, names, onChange }: { node: Schema; option: string; path: Path; value: unknown; note?: ReactNode; names?: Names; onChange: (value: unknown) => void }) {
  const title = typeof node.title === 'string' ? node.title : option;
  const fallback = node.default;
  const setOption = (next: unknown) => onChange(next === fallback ? undefined : next);
  const choices = choicesOf(node);
  const named = typeof node.references === 'string' ? names?.[node.references] : undefined;
  let box: ReactNode;
  let unit = '';
  if (named) {
    box = <NamePicker label={title} node={node} names={named} value={value} onChange={onChange} />;
  } else if (node.type === 'boolean') {
    const on = (value ?? fallback) === true;
    box = (
      <ChoiceBox
        label={title}
        text={on ? 'on' : 'off'}
        entries={[
          { label: 'Off', current: !on, onClick: () => setOption(false) },
          { label: 'On', current: on, onClick: () => setOption(true) },
        ]}
      />
    );
  } else if (choices) {
    const current = String(value ?? fallback ?? '');
    box = <ChoiceBox label={title} text={choices.find((c) => String(c.value) === current)?.title ?? current} entries={choices.map((c) => ({ label: c.title, current: String(c.value) === current, onClick: () => setOption(c.value) }))} />;
  } else if (isText(node)) {
    const nullable = ((node.anyOf as Schema[] | undefined) ?? [node]).some((b) => b.type === 'null');
    box = <TextBox value={typeof value === 'string' ? value : ''} placeholder={nullable ? 'none' : typeof fallback === 'string' ? fallback : undefined} label={title} onChange={(text) => onChange(text)} />;
  } else {
    // (a number: in its unit, within its bounds, a whole one if it must
    // be; emptied, none or its default)
    const branches = (node.anyOf as Schema[] | undefined) ?? [node];
    const nullable = branches.some((b) => b.type === 'null');
    const number = branches.find((b) => b.type !== 'null') ?? node;
    const whole = (n: number) => (number.type === 'integer' ? Math.round(n) : n);
    const given = node.unit ?? number.unit;
    unit = unitText(typeof given === 'string' ? given : null);
    box = (
      <NumberInput
        value={typeof value === 'number' ? value : undefined}
        label={title}
        placeholder={nullable ? 'auto' : typeof fallback === 'number' ? String(fallback) : undefined}
        valid={(n) => withinBounds(whole(n), [number])}
        onChange={(n) => setOption(whole(n))}
        onClear={nullable || fallback !== undefined ? () => setOption(undefined) : undefined}
      />
    );
  }
  return (
    <ProblemField path={path} label={title}>
      <Row title={title} titleProps={{ title: about(node.description, option) }} sub={note} box={box} unit={unit} />
    </ProblemField>
  );
}

// Whether an option fits in the box of a row (see OptionLine): a yes or
// no, a choice of a few, a number, or a short text (e.g. a name; or none)
function inBox(defs: Defs | undefined, node: Schema): boolean {
  const resolved = defs ? resolve(node, defs) : node;
  if (resolved.type === 'boolean' || choicesOf(resolved) || isText(resolved) || typeof node.references === 'string') return true;
  const branches = ((resolved.anyOf as Schema[] | undefined) ?? [resolved]).filter((b) => b.type !== 'null');
  return branches.length > 0 && branches.every((b) => b.type === 'number' || b.type === 'integer');
}

// Whether an option is a plain text (or none): of no format (e.g. not a
// unit, a file or an expression), which a box holds
function isText(node: Schema): boolean {
  const branches = ((node.anyOf as Schema[] | undefined) ?? [node]).filter((b) => b.type !== 'null');
  return branches.length > 0 && branches.every((b) => b.type === 'string' && b.format === undefined && b.enum === undefined);
}

// The box of a plain text option (see isText): set as it is entered or
// left; emptied, left out (none, or its default)
function TextBox({ value, placeholder, label, onChange }: { value: string; placeholder?: string; label: string; onChange: (text: string | undefined) => void }) {
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    if (text === null) return;
    const next = text.trim();
    setText(null);
    if (next !== value) onChange(next || undefined);
  };
  return (
    <span className="gm-text-box">
      <TextField value={text ?? value} placeholder={placeholder} label={label} mono onChange={setText} onBlur={commit} onKeyDown={(event) => event.key === 'Enter' && commit()} />
    </span>
  );
}

// An option that does not fit in the box of a row (e.g. a formula, a list
// of numbers, options of their own), a row of its own (the home of its
// problems, at its path): its title, and its field across the row under
// it, in its unit
function WideOptionRow({ defs, project, node, option, path, value, onChange }: { defs: Defs; project: string; node: Schema; option: string; path: Path; value: unknown; onChange: (value: unknown) => void }) {
  const resolved = resolve(node, defs);
  const title = typeof node.title === 'string' ? node.title : typeof resolved.title === 'string' ? resolved.title : option;
  const given = node.unit ?? resolved.unit;
  return (
    <ProblemField path={path} label={title}>
      <Row title={title} titleProps={{ title: about(node.description ?? resolved.description, option) }} wide>
        <div className="sh-under">
          <SchemaField defs={defs} node={node} project={project} value={value} onChange={onChange} />
          {typeof given === 'string' && <span className="sh-unit">{unitText(given)}</span>}
        </div>
      </Row>
    </ProblemField>
  );
}

// The options of an item (e.g. the formula of an anisotropy, the largest
// height of a height profile, the R_V of an extinction law), a row each:
// in its box if it fits (see inBox), else across the row; of the options
// of its type (properties), its path, its values (item), and what sets one
function OptionRows({ ctx, properties, keys, path, item, onChange }: { ctx: Ctx; properties: Record<string, Schema>; keys: string[]; path: Path; item: Options; onChange: (option: string, value: unknown) => void }) {
  const { defs, project } = ctx;
  if (!defs) return null;
  return keys
    .filter((key) => key in properties)
    .map((key) =>
      inBox(defs, properties[key]) ? (
        <OptionRow key={key} node={properties[key]} option={key} path={[...path, key]} value={item[key]} names={namesOf(ctx.options)} onChange={(next) => onChange(key, next)} />
      ) : (
        <WideOptionRow key={key} defs={defs} project={project} node={properties[key]} option={key} path={[...path, key]} value={item[key]} onChange={(next) => onChange(key, next)} />
      ),
    );
}

// The options of a member of a family that its rows show (see
// OptionRows), but those set otherwise (without): those it must be given
// first, then the others, in their order
function optionsOf(defs: Defs | undefined, member: Schema | undefined, without: Set<string>): string[] {
  const node = restOf(defs, member, without);
  if (!node) return [];
  const required = (node.required ?? []) as string[];
  return [...required, ...Object.keys(node.properties as Record<string, Schema>).filter((key) => !required.includes(key))];
}

// A single setting of a component (e.g. its pressure support, the
// extinction law of its dust), a row of its own: its title, and in its box
// its type (or none), its options a row each and its parameters under it;
// of options of their own (e.g. clouds), on or off and those options
function SingleLine({ ctx, part, path, rings }: { ctx: Ctx; part: PartInfo; path: Path; rings: number[] | null }) {
  const { defs, options, params, set } = ctx;
  const value = getAt(options, path);
  const item = isObject(value) ? value : null;
  let pick: ReactNode;
  let rows: ReactNode = null;
  if (part.family === null) {
    const start = part.def && defs?.[part.def] ? startOfDef(defs[part.def]) : {};
    pick = (
      <ChoiceBox
        label={part.title}
        text={item ? 'on' : 'off'}
        entries={[
          { label: 'Off', current: item === null, onClick: () => set(path, undefined) },
          { label: 'On', description: part.description, current: item !== null, onClick: () => item === null && set(path, start) },
        ]}
      />
    );
    if (item && part.def && defs?.[part.def]) {
      const node = defs[part.def];
      rows = <OptionRows ctx={ctx} properties={(node.properties ?? {}) as Record<string, Schema>} keys={optionsOf(defs, node, new Set())} path={path} item={item} onChange={(key, next) => set([...path, key], next, { moved: inPlace })} />;
    }
  } else {
    const family = part.family;
    pick = (
      <TypePick
        items={typesOf(defs, family, part.types)}
        value={String(item?.type ?? '')}
        text={item ? String(item.type) : 'none'}
        none={part.optional ? 'None' : undefined}
        label={part.title}
        onChange={(type) => set(path, type === '' ? undefined : retyped(defs, family, item, type))}
      />
    );
    const member = memberOf(defs, family, item?.type);
    if (item) {
      rows = <OptionRows ctx={ctx} properties={(member?.properties ?? {}) as Record<string, Schema>} keys={optionsOf(defs, member, new Set(['type']))} path={path} item={item} onChange={(key, next) => set([...path, key], next, { moved: inPlace })} />;
    }
  }
  return (
    <>
      <ProblemField path={path} label={part.title}>
        <Row title={part.title} titleProps={{ title: about(part.description, String(path[path.length - 1])) }} box={pick} />
      </ProblemField>
      {rows}
      {item && part.family !== null && <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} />}
    </>
  );
}

// The gas disks of the mass whose densities the pressure support of a
// disk takes (by default, the disks of the mass that follow it): a row of
// its own, a menu of the parts of the mass, each in or out
function FluidLine({ ctx, component, base }: { ctx: Ctx; component: Options; base: Path }) {
  const { defs, options, set } = ctx;
  const path = [...base, 'fluid'];
  const node = propertiesOfType(defs, component.type).fluid ?? {};
  const title = typeof node.title === 'string' ? node.title : 'fluid';
  return (
    <ProblemField path={path} label={title}>
      <Row
        title={title}
        titleProps={{ title: about(node.description, 'fluid') }}
        box={<NamePicker label={title} node={node} names={namesOf(options).mass ?? []} value={component.fluid} none="The disks that follow it" onChange={(next) => set(path, next, { moved: inPlace })} />}
      />
    </ProblemField>
  );
}

// The names of a galaxy that its options can give, by what they name (see
// referencesOf): of its components (those named), and of the parts of its
// mass
type Names = Partial<Record<string, string[]>>;

function namesOf(options: Options): Names {
  const named = (items: unknown) => asList(items).map((item) => item.name).filter((name): name is string => typeof name === 'string' && name !== '');
  return { components: named(options.components), mass: named(options.mass) };
}

// An option that gives names of the galaxy (see namesOf), one or several
// as its schema takes them: a menu of those it can give, each chosen (of
// one) or in or out (of several); what none is, if it can be none (e.g.
// "The disks that follow it", by default); a name given that the galaxy
// has not is kept (in the menu, as missing). One name of an option that
// takes one or a list is given alone.
function NamePicker({ label, node, names, value, none = 'None', onChange }: { label: string; node: Schema; names: string[]; value: unknown; none?: string; onChange: (value: unknown) => void }) {
  const branches = (node.anyOf as Schema[] | undefined) ?? [node];
  const one = branches.some((b) => b.type === 'string');
  const many = branches.some((b) => b.type === 'array');
  const chosen = typeof value === 'string' ? [value] : Array.isArray(value) ? value.filter((name): name is string => typeof name === 'string') : [];
  const set = (next: string[]) => onChange(next.length === 0 ? undefined : one && next.length === 1 ? next[0] : next);
  const shown = (name: string) => (names.includes(name) ? name : `${name} (missing)`);
  const text = chosen.length > 0 ? chosen.join(', ') : one && !many && node.default === undefined ? 'none' : none;
  return (
    <ChoiceBox
      label={label}
      width={260}
      text={<span data-default={chosen.length === 0 || undefined}>{text}</span>}
      title={text}
      entries={[
        // (none, if it can be: an option of one name required cannot)
        ...(many || node.default !== undefined ? [{ label: none, current: chosen.length === 0, onClick: () => set([]) }] : []),
        ...[...names, ...chosen.filter((name) => !names.includes(name))].map((name) => ({
          label: shown(name),
          current: chosen.includes(name),
          onClick: () => set(many ? (chosen.includes(name) ? chosen.filter((n) => n !== name) : [...chosen, name]) : [name]),
        })),
        ...(names.length === 0 && chosen.length === 0 ? [{ label: 'The galaxy has none to name', onClick: () => {}, disabled: true }] : []),
      ]}
    />
  );
}

// A list of traits (e.g. the velocity of a disk), an item under its title
// and its keys (of its traits and their heights): the rows of each trait,
// with the height paired with it (or one that they share, after them),
// and at their foot what adds one; folded, their types, directions and
// heights
function TraitGroup({ ctx, part, base, rings, fold }: { ctx: Ctx; part: PartInfo; base: Path; rings: number[] | null; fold: Fold }) {
  const { defs, draft, options, params } = ctx;
  const family = part.family!;
  const listPath = [...base, part.option];
  const items = asList(getAt(options, listPath));
  const heights = part.heights;
  const hpath = heights ? [...base, heights.option] : null;
  const given = hpath ? getAt(options, hpath) : undefined;
  // (one height trait that every item shares: one alone, of several items;
  // else one for each item)
  const shared = !!heights && items.length > 1 && given !== undefined && given !== null && !Array.isArray(given);
  // (the height a new trait starts with: a copy of the last, else the start
  // of the first type the component takes)
  const newHeight = (): Options | null => {
    const last = asList(given).at(-1);
    if (last) return structuredClone(last);
    const first = heights?.family ? typesOf(defs, heights.family, heights.types)[0] : undefined;
    return first ? startOf(defs, heights!.family!, first.value) : null;
  };
  const add = (type: string) => {
    const start = withDirection(startOf(defs, family, type, items.map((item) => String(item.name ?? ''))), part);
    draft.edit((s) => {
      let next = setAt(s.options, listPath, asOneOrList([...asList(getAt(s.options, listPath)), start]) ?? []);
      // (a trait whose height must be given comes with one, unless they
      // share one)
      if (heights && !heights.nullable && !shared && hpath) {
        const height = newHeight();
        if (height) next = setAt(next, hpath, asOneOrList([...asList(getAt(next, hpath)), height]));
      }
      return { ...s, options: next };
    });
    fold.show();
  };
  const remove = (index: number) => {
    const perItem = heights && !shared ? hpath : null;
    const moves = [removedFrom(listPath, index), ...(perItem ? [removedFrom(perItem, index)] : [])];
    draft.edit(
      (s) => {
        let next = setAt(s.options, [...listPath, index], undefined);
        if (perItem) {
          const list = getAt(next, perItem);
          if (Array.isArray(list)) next = setAt(next, [...perItem, index], undefined);
          else if (list !== undefined && index === 0) next = setAt(next, perItem, undefined);
        }
        return { ...s, options: next };
      },
      { moved: (owner) => moves.reduce<Path | null>((path, move) => (path === null ? null : move(path)), owner) },
    );
  };
  // (one height for all: the first given; a height for each, of one they
  // shared: a copy of it each, so that none changes, those that may have
  // none too)
  const share = (one: boolean) =>
    draft.edit((s) => {
      const first = asList(getAt(s.options, hpath!))[0] ?? newHeight();
      return { ...s, options: setAt(s.options, hpath!, one ? first : items.map(() => structuredClone(first))) };
    });
  const types = typesOf(defs, family, part.types);
  // (heights that can be none show where they are given; none given, what
  // gives one to all)
  const hlist = Array.isArray(given) ? given : given === undefined || given === null ? [] : [given];
  const noHeights = !!heights && heights.nullable && !hlist.some(isObject);
  const shown = (i: number) => !!heights && !shared && (!heights.nullable || isObject(hlist[i]));
  const heightActions = heights !== null && hpath !== null && (noHeights || (items.length > 1 && (shared || given !== undefined)));
  const typeOf = (value: unknown) => (isObject(value) ? String(value.type) : '');
  const summary =
    items.length === 0
      ? 'none'
      : [
          ...items.map((item, i) => (
            <span key={i}>
              {i > 0 && ' · '}
              {typeOf(item)}
              {typeof item.direction === 'string' && (
                <span className="gm-dir">
                  <DirectionMark direction={item.direction} />
                  {item.direction}
                </span>
              )}
              {shown(i) && ` ↳ ${typeOf(hlist[i])}`}
            </span>
          )),
          ...(shared ? [<span key="all"> · ↳ all {typeOf(hlist[0])}</span>] : []),
        ];
  return (
    <Group
      title={part.title}
      keys={keysOf(part.title, [part.option, ...(heights ? [heights.option] : [])])}
      description={part.description}
      path={listPath}
      fold={fold}
      summary={summary}
      free={freeCount(ctx, [...ownedBy(params, listPath), ...(hpath ? ownedBy(params, hpath) : [])])}
      add={
        <>
          {types.length === 1 ? (
            <button type="button" className="gm-plus" title={types[0].description} onClick={() => add(types[0].value)}>
              + add
            </button>
          ) : (
            <DropMenu
              label={`Add to the ${part.title.toLowerCase()}`}
              width={300}
              entries={types.map((t) => ({ label: t.label, description: t.description, onClick: () => add(t.value) }))}
              target={
                <button type="button" className="gm-plus">
                  + add
                </button>
              }
            />
          )}
          {heightActions &&
            (noHeights ? (
              <button type="button" className="gm-plus" title={heights.description} onClick={() => ctx.set(hpath, newHeight())}>
                + height
              </button>
            ) : (
              <button type="button" className="gm-plus" onClick={() => share(!shared)}>
                {shared ? 'a height for each' : 'one height for all'}
              </button>
            ))}
        </>
      }
    >
      {items.map((item, i) => (
        <div key={i} className="gm-trait">
          <ItemLine ctx={ctx} part={part} path={[...listPath, i]} item={item} rings={rings} onRemove={() => remove(i)} />
          {shown(i) && <HeightLine ctx={ctx} part={heights!} path={[...hpath!, i]} count={items.length} rings={rings} />}
        </div>
      ))}
      {heights && shared && (
        <div className="gm-trait">
          <HeightLine ctx={ctx} part={heights} path={[...hpath!, 0]} count={1} rings={rings} all />
        </div>
      )}
      {items.length === 0 && <Row title={part.title} sub="none" />}
    </Group>
  );
}

// One item of a family (e.g. the light of a component)
function OneItem({ ctx, part, path, rings, onRemove }: { ctx: Ctx; part: PartInfo; path: Path; rings: number[] | null; onRemove?: () => void }) {
  const item = getAt(ctx.options, path);
  return (
    <div className="gm-trait">
      <ItemLine ctx={ctx} part={part} path={path} item={isObject(item) ? item : {}} rings={rings} onRemove={onRemove} />
    </div>
  );
}

// The title of the row of the type of an item: of a trait, its profile;
// of another (e.g. a selection, a light), its type
function typeTitle(family: string): string {
  return /^[rvdz]pt$/.test(family) ? 'Profile' : 'Type';
}

// An item's rows: its type and what removes it (as it is pointed at), its
// direction, and its other options, a row each; its parameters a row each
// under them
function ItemLine({ ctx, part, path, item, rings, onRemove }: { ctx: Ctx; part: PartInfo; path: Path; item: Options; rings: number[] | null; onRemove?: () => void }) {
  const { defs, params, set } = ctx;
  const family = part.family!;
  const member = memberOf(defs, family, item.type);
  const properties = (member?.properties ?? {}) as Record<string, Schema>;
  const without = new Set(['type', ...(part.directions ? ['direction'] : [])]);
  const directions = part.directions ? choicesOf(properties.direction)?.filter((d) => part.directions!.includes(String(d.value))) : null;
  const direction = String(item.direction ?? properties.direction?.default ?? '');
  return (
    <>
      <Row
        title={typeTitle(family)}
        box={<TypePick items={typesOf(defs, family, part.types)} value={String(item.type ?? '')} text={String(item.type ?? '')} label={`The type of the ${part.title.toLowerCase()}`} onChange={(type) => set(path, retyped(defs, family, item, type))} />}
        tools={onRemove && <Close label="Remove it" onClick={onRemove} />}
      />
      {directions && directions.length > 0 && (
        <Row
          title="Direction"
          box={
            <ChoiceBox
              label="Its direction"
              text={
                <>
                  <DirectionMark direction={direction} />
                  {direction}
                </>
              }
              title={directions.find((d) => String(d.value) === direction)?.title ?? direction}
              entries={directions.map((d) => ({ label: d.title, current: String(d.value) === direction, onClick: () => set(path, { ...item, direction: d.value }) }))}
            />
          }
        />
      )}
      <OptionRows ctx={ctx} properties={properties} keys={optionsOf(defs, member, without)} path={path} item={item} onChange={(key, next) => set([...path, key], next, { moved: inPlace })} />
      <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} />
    </>
  );
}

// The options of a height, as its rows show them under those of its
// trait: its name, as its profile, titled as the height's (else two rows
// of the block are 'Name')
function heightProperties(member: Schema | undefined): Record<string, Schema> {
  const properties = (member?.properties ?? {}) as Record<string, Schema>;
  return 'name' in properties ? { ...properties, name: { ...properties.name, title: 'Height name' } } : properties;
}

// The height trait paired with a trait (or the one they share): its type,
// or none if it can be, and its parameters a row each under it
function HeightLine({ ctx, part, path, count, rings, all }: { ctx: Ctx; part: PartInfo; path: Path; count: number; rings: number[] | null; all?: boolean }) {
  const { defs, draft, options, params } = ctx;
  const value = getAt(options, path);
  const item = isObject(value) ? value : null;
  const family = part.family!;
  const set = (next: unknown) =>
    draft.edit((s) => {
      // (a list of a height for each item, of nulls but this one; one
      // alone is the one they share)
      const list = path.slice(0, -1);
      const index = path[path.length - 1] as number;
      const current = getAt(s.options, list);
      const items: unknown[] = Array.isArray(current) ? [...current] : current === undefined ? [] : [current];
      while (items.length < Math.max(count, index + 1)) items.push(null);
      items[index] = next;
      const trimmed = items.every((h) => h === null) ? undefined : items.length === 1 ? items[0] : items;
      return { ...s, options: setAt(s.options, list, trimmed) };
    });
  const member = memberOf(defs, family, item?.type);
  return (
    <>
      <Row
        title="Height profile"
        sub={all && 'of them all'}
        titleProps={{ title: part.title }}
        box={
          <TypePick
            items={typesOf(defs, family, part.types)}
            value={String(item?.type ?? '')}
            text={item ? String(item.type) : 'none'}
            none={part.nullable ? 'The same at every height' : undefined}
            label={part.title}
            onChange={(type) => set(type === '' ? null : retyped(defs, family, item, type))}
          />
        }
      />
      {item && <OptionRows ctx={ctx} properties={heightProperties(member)} keys={optionsOf(defs, member, new Set(['type']))} path={path} item={item} onChange={(key, next) => set(next === undefined ? omit(item, key) : { ...item, [key]: next })} />}
      {item && <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} limit={typeof item.zmax === 'number' ? item.zmax : undefined} />}
    </>
  );
}

// Options of their own (e.g. the clouds of a disk), as a form
function ObjectItem({ ctx, part, path, onRemove }: { ctx: Ctx; part: PartInfo; path: Path; onRemove?: () => void }) {
  const { defs, options, set, project } = ctx;
  const value = getAt(options, path);
  if (!defs || !part.def || !defs[part.def]) return null;
  return (
    <div className="gm-form gm-object">
      <SchemaForm defs={defs} def={part.def} project={project} value={isObject(value) ? value : {}} onChange={(next) => set(path, next)} />
      {onRemove && <Close label={`Remove the ${part.title.toLowerCase()}`} onClick={onRemove} />}
    </div>
  );
}

// ---------------------------------------------------------------------
// A part of the mass

// The components a part of the mass can follow (e.g. a traced disk, a
// disk; a traced spheroid, a spheroid): those of its kind, the last word
// of their types
function followable(components: Options[], type: unknown): Options[] {
  return components.filter((c) => nameBase(String(c.type)) === nameBase(String(type)));
}

// A part of the mass: a piece as a component is (its name and type, and
// folded, its parts, what it follows and its numbers in a few words);
// unfolded, a row each of what it follows and of its parts of a type
// (e.g. the profile of a halo), and its parameters and its options, each
// an item that folds
function MassPiece({
  ctx,
  index,
  item,
  colour,
  components,
  open,
  selected,
  onFold,
  onSelect,
  onRekey,
}: {
  ctx: Ctx;
  index: number;
  item: Options;
  // Its colour (a token: of the component it follows, if it does)
  colour: string;
  components: Options[];
  open: boolean;
  selected: boolean;
  onFold: (line: HTMLElement) => void;
  onSelect: (line: HTMLElement) => void;
  onRekey: (from: string, to: string | null) => void;
}) {
  const { defs, options, params, set } = ctx;
  const path: Path = ['mass', index];
  const refs = referencesOf(defs, 'mass_component', item.type);
  const follows = Object.entries(refs).filter(([, what]) => what === 'components').map(([key]) => key);
  const followed = follows.map((key) => item[key]).find((name) => typeof name === 'string');
  // (its options, each where it goes: the components it follows; its parts
  // of a type, e.g. the profile of a halo, a row each as a single setting
  // of a component; the others with its options)
  const properties = defs ? propertiesOf(memberOf(defs, 'mass_component', item.type), defs) : { properties: {} as Record<string, Schema>, required: [] as string[] };
  const keys = Object.keys(properties.properties).filter((key) => !HEAD_OPTIONS.has(key) && !follows.includes(key));
  const familyOf = (key: string) => familyOfOption(defs, 'mass_component', item.type, key);
  const typed = keys.filter((key) => {
    const family = familyOf(key);
    return family !== null && typesOf(defs, family).length > 0;
  });
  const others = keys.filter((key) => !typed.includes(key));
  // (its own parameters: not those of its parts of a type, under them)
  const owned = ownedBy(params, path).filter((p) => !typed.some((key) => startsWith(p.owner, [...path, key])));
  const partOf = (key: string): PartInfo => ({
    option: key,
    title: typeof properties.properties[key].title === 'string' ? properties.properties[key].title : key,
    description: typeof properties.properties[key].description === 'string' ? properties.properties[key].description : undefined,
    family: familyOf(key),
    def: null,
    many: false,
    optional: !properties.required.includes(key),
    nullable: false,
    types: null,
    directions: null,
    heights: null,
  });
  const name = String(item.name ?? '');
  const key = massKey(name);
  // (in a few words: the types of what it is made of, e.g. the profile of a
  // halo; what it follows; its numbers)
  const inner = Object.entries(item)
    .filter(([option, value]) => option !== 'type' && isObject(value) && typeof value.type === 'string')
    .map(([option, value]) => titled(defs, familyOfOption(defs, 'mass_component', item.type, option) ?? '', String((value as Options).type)).label);
  const words = [...inner, followed ? `follows ${String(followed)}` : null, ...owned.slice(0, 3).map((p) => paramText(ctx, p))].filter(Boolean);
  // (the components it can follow; the one it follows, if not of them)
  const choices = followable(components, item.type).map((c) => componentName(c, components.indexOf(c)));
  const foldOf = foldsOf(ctx, key);
  // (what refers to it by name, e.g. a halo that responds to it, with it;
  // its open items, and what the sheet shows of it)
  const rename = (to: string) => {
    if (asList(options.mass).some((m, i) => i !== index && m.name === to)) return;
    const old = item.name;
    ctx.folds.rename(key, massKey(to));
    onRekey(key, massKey(to));
    ctx.draft.edit(
      (s) => {
        const named = setAt(s.options, [...path, 'name'], to);
        return { ...s, options: typeof old === 'string' ? withReferencesRenamed(defs, named, 'mass', old, to) : named };
      },
      { moved: inPlace },
    );
  };
  const remove = () => {
    set(path, undefined, { moved: removedFrom(['mass'], index) });
    onRekey(key, null);
  };
  return (
    <div className="sh-piece" data-open={open || undefined} data-selected={selected || undefined} style={{ ['--piece' as string]: `var(--${colour})` }}>
      <ProblemField path={path} label={name}>
      <PieceHead
        kind="part of the mass"
        name={name}
        type={titled(defs, 'mass_component', String(item.type)).label}
        summary={words.join(' · ')}
        open={open}
        selected={selected}
        onFold={onFold}
        onSelect={onSelect}
        onRename={rename}
        menu={[{ label: 'Remove', onClick: remove }]}
        menuTitle="Rename, remove"
      />
      </ProblemField>
      {open && (
        <div className="sh-piece-body">
          {follows.map((option) => (
            <Row
              key={option}
              title="Follows"
              titleProps={{ title: option }}
              sub={choices.length === 0 && typeof item[option] !== 'string' && 'no component of its kind to follow'}
              box={
                (choices.length > 0 || typeof item[option] === 'string') && (
                  <TypePick
                    items={[...(typeof item[option] === 'string' && !choices.includes(item[option]) ? [item[option]] : []), ...choices].map((choice) => ({ value: choice, label: choice }))}
                    value={String(item[option] ?? '')}
                    text={typeof item[option] === 'string' ? item[option] : undefined}
                    label="The component it follows"
                    onChange={(choice) => set([...path, option], choice)}
                  />
                )
              }
            />
          ))}
          {typed.map((option) => (
            <SingleLine key={option} ctx={ctx} part={partOf(option)} path={[...path, option]} rings={null} />
          ))}
          {owned.length > 0 && (
            <Group title="Parameters" fold={foldOf('parameters')} summary={owned.map((p) => paramText(ctx, p)).join(' · ')} free={freeCount(ctx, owned)}>
              <ParamRows ctx={ctx} owned={owned} rings={null} />
            </Group>
          )}
          {others.length > 0 && (
            <Group title="Options" keys={others.join(' · ')} fold={foldOf('options')} summary={others.filter((option) => item[option] !== undefined).map((option) => optionText(item, option)).join(' · ') || 'as by default'}>
              <OtherOptions ctx={ctx} owner={item} family="mass_component" base={path} keys={others} />
            </Group>
          )}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------
// Small parts

// A type of a family to choose (e.g. of a velocity trait), in the box of a
// row: its title (or the text given, e.g. its type), a menu of the types,
// each with what it is; none, if it can be
function TypePick({ items, value, onChange, label, none, text }: { items: TypeChoice[]; value: string; onChange: (type: string) => void; label: string; none?: string; text?: string }) {
  const current = items.find((t) => t.value === value);
  return (
    <ChoiceBox
      label={label}
      width={300}
      text={text ?? current?.label ?? (value === '' ? (none ?? 'Choose…') : value)}
      title={current?.label}
      entries={[
        ...(none ? [{ label: none, current: value === '', onClick: () => onChange('') }] : []),
        ...items.map((t) => ({ label: t.label, description: t.description, current: t.value === value, onClick: () => onChange(t.value) })),
      ]}
    />
  );
}

type RingsForm = 'sep' | 'len' | 'list';

// The radii of the rings (or shells): {max, sep}, {max, len} or a list of
// them; a row of how they are given (how many, and how far they reach,
// under it; a change of form keeps the reach of the rings and about their
// number), and of their largest radius and their separation or number,
// or the list of them; what removes them, if they can be; and
// where they are, marks along a line
function RingsRows({ ctx, unit, value, onChange, onRemove }: { ctx: Ctx; unit: string; value: unknown; onChange: (value: unknown) => void; onRemove?: () => void }) {
  const form: RingsForm = Array.isArray(value) ? 'list' : isObject(value) && 'len' in value ? 'len' : 'sep';
  const radii = ringRadii(value);
  const max = radii.length ? radii[radii.length - 1] : 16;
  const options = isObject(value) ? value : {};
  const toForm = (next: RingsForm) => {
    const count = Math.max(radii.length, 2);
    if (next === 'sep') onChange({ max, sep: roundStep(max / (count - 1)) });
    else if (next === 'len') onChange({ max, len: count });
    else onChange(radii);
  };
  const positive = (v: number) => Number.isFinite(v) && v > 0;
  const reach = ctx.kpcPerArcsec !== null && radii.length > 0 ? ` · to ${significant(max * ctx.kpcPerArcsec, 3)} kpc` : '';
  return (
    <div className="gm-rings">
      <Row
        title="Radii"
        sub={`${radii.length} ${unit}${reach}`}
        box={
          <ChoiceBox
            label={`How the ${unit} are given`}
            width={220}
            text={{ sep: 'every', len: 'count', list: 'list' }[form]}
            entries={[
              { label: 'Evenly, every so far', current: form === 'sep', onClick: () => toForm('sep') },
              { label: 'Evenly, so many', current: form === 'len', onClick: () => toForm('len') },
              { label: 'At the radii given', current: form === 'list', onClick: () => toForm('list') },
            ]}
          />
        }
        tools={onRemove && <Close label={`Remove the ${unit}`} onClick={onRemove} />}
      />
      {form === 'list' ? (
        <RadiiText radii={radii} onCommit={onChange} />
      ) : (
        <>
          <Row
            title="Largest radius"
            box={<NumberInput value={numberOr(options.max)} label="The largest radius" valid={positive} settled onChange={(m) => onChange({ ...options, max: m })} />}
            unit="″"
          />
          {form === 'sep' ? (
            <Row title="Separation" box={<NumberInput value={numberOr(options.sep)} label="The separation" valid={positive} settled onChange={(sep) => onChange({ ...options, sep })} />} unit="″" />
          ) : (
            <Row title="Number" box={<NumberInput value={numberOr(options.len)} label="The number" valid={(n) => Number.isInteger(n) && n >= 2} settled onChange={(len) => onChange({ ...options, len })} />} />
          )}
        </>
      )}
      {radii.length > 0 && (
        <div className="gm-ring-line" title={radii.map((r) => `${r}″`).join(', ')}>
          {radii.map((r, i) => (
            <i key={i} style={{ left: `${(r / (max || 1)) * 100}%` }} />
          ))}
        </div>
      )}
    </div>
  );
}

// Radii given as a list, as typed (by commas or spaces): set as it is
// left, if each reads as a number (not as typed: a list on the way to
// another, e.g. shorter, would resample the values of each ring, see
// NumberInput settled)
function RadiiText({ radii, onCommit }: { radii: number[]; onCommit: (radii: number[]) => void }) {
  const [text, setText] = useState<string | null>(null);
  return (
    <textarea
      className="gm-radii"
      value={text ?? radii.join(', ')}
      rows={2}
      onChange={(event) => setText(event.currentTarget.value)}
      onBlur={() => {
        const numbers = (text ?? '').split(/[\s,]+/).filter(Boolean).map(Number);
        if (text !== null && numbers.length >= 2 && numbers.every(Number.isFinite) && numbers.join() !== radii.join()) onCommit(numbers);
        setText(null);
      }}
      aria-label="The radii (arcsec)"
      spellCheck={false}
    />
  );
}

// The colour of a role of components (e.g. 'line'; the tokens role-* of
// the palette, see palette.ts)
function roleTone(role: string): string {
  return `var(--role-${role})`;
}

// The tag of the role of a component (its light: lines, continuum or dust),
// in the colour of its role
function RoleTag({ role, title }: { role: string; title: string }) {
  return <Tag tone={roleTone(role)}>{title.toLowerCase()}</Tag>;
}

// An option of text of a component (e.g. the unit of its light) as a row,
// its field as wide as a box of lines: set as it is entered or left
// (emptied: left out)
function TextLine({ ctx, owner, base, option, placeholder }: { ctx: Ctx; owner: Options; base: Path; option: string; placeholder: string }) {
  const node = propertiesOfType(ctx.defs, owner.type)[option] ?? {};
  const title = typeof node.title === 'string' ? node.title : option;
  const value = typeof owner[option] === 'string' ? (owner[option] as string) : '';
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    if (text === null) return;
    const next = text.trim();
    setText(null);
    if (next !== value) ctx.set([...base, option], next || undefined, { moved: inPlace });
  };
  return (
    <Row
      title={title}
      titleProps={{ title: about(node.description, option) }}
      wideBox
      box={
        <span className="gm-text-line">
          <TextField value={text ?? value} placeholder={placeholder} label={title} mono onChange={setText} onBlur={commit} onKeyDown={(event) => event.key === 'Enter' && commit()} />
        </span>
      }
    />
  );
}

// The self-absorption of a component of lines (see the library's
// LineOpacity): unfolded, the coefficients of its lines, density traits
// as its density traits are (of the types it takes), a list of one line
// without a name or one of each named line; at its foot, what removes it
function SelfAbsorptionGroup({
  ctx,
  part,
  parts,
  base,
  component,
  rings,
  foldOf,
}: {
  ctx: Ctx;
  part: PartInfo;
  parts: PartInfo[];
  base: Path;
  component: Options;
  rings: number[] | null;
  foldOf: (key: string) => Fold;
}) {
  const path = [...base, part.option];
  const names = lineList(component.lines).map(lineName);
  const density = parts.find((p) => p.option === 'rptraits');
  const coefficients = (option: string, title: string): PartInfo => ({
    option,
    title,
    description: 'The coefficient 1/S of the line (S its source function): density polar traits, which add up',
    family: 'rpt',
    def: null,
    many: true,
    optional: false,
    nullable: false,
    types: density?.types ?? null,
    directions: null,
    heights: null,
  });
  return (
    <Group
      title={part.title}
      description={part.description}
      path={path}
      fold={foldOf(part.option)}
      summary={names.length > 0 ? `of ${names.join(', ')}` : 'of its line'}
      free={freeCount(ctx, ownedBy(ctx.params, path))}
      add={
        <button type="button" className="gm-plus" onClick={() => ctx.set(path, undefined)}>
          remove
        </button>
      }
    >
      {names.length === 0 ? (
        <TraitGroup ctx={ctx} part={coefficients('coefficients', 'Coefficients')} base={path} rings={rings} fold={foldOf(`${part.option}.coefficients`)} />
      ) : (
        names.map((name) => <TraitGroup key={name} ctx={ctx} part={coefficients(name, `Coefficients of ${name}`)} base={[...path, 'coefficients']} rings={rings} fold={foldOf(`${part.option}.${name}`)} />)
      )}
    </Group>
  );
}

// The bands of a component of a continuum, in its row, in a box as its
// lines are: every band by default; else the bands named (of the section
// bands of a setup), each that can be removed, and a field that names one
function BandsLine({ bands: value, onChange }: { bands: unknown; onChange: (bands: unknown) => void }) {
  const [text, setText] = useState('');
  const bands = lineList(value);
  const named = bands.map(lineName);
  const set = (next: unknown[]) => onChange(next.length === 0 ? undefined : next.length === 1 ? next[0] : next);
  const add = () => {
    const name = text.trim();
    if (name && !named.includes(name)) set([...bands, name]);
    setText('');
  };
  return (
    <div className="gm-lines-box">
      {bands.map((band, i) => (
        <span key={i} className="gm-line" title={i === 0 ? 'Its flux from the density' : 'A ratio of flux to the first'}>
          {lineName(band)}
          <button type="button" className="gm-x" aria-label={`Remove the band ${lineName(band)}`} onClick={() => set(bands.filter((_, j) => j !== i))}>
            ×
          </button>
        </span>
      ))}
      <input
        className="gm-lines-input"
        value={text}
        placeholder={bands.length === 0 ? 'every band' : '+ band'}
        aria-label="Name a band (of the bands of a setup)"
        spellCheck={false}
        onChange={(event) => setText(event.currentTarget.value)}
        onKeyDown={(event) => event.key === 'Enter' && add()}
        onBlur={add}
      />
    </div>
  );
}

// The lines of a component of lines, in its row: by default one line
// at the velocity of the spectral axis, whatever it is; else lines of the
// catalogue (or of the configuration, kept as they are), the first the one
// whose flux the density gives, the others of a ratio of flux to it
function LinesLine({ lines: value, onChange }: { lines: unknown; onChange: (lines: unknown) => void }) {
  const catalogue = (useLines().data ?? []) as { name: string; rest: string }[];
  const lines = lineList(value);
  const rests = new Map(catalogue.map((l) => [l.name, l.rest]));
  const set = (next: unknown[]) => onChange(next.length === 0 ? undefined : next.length === 1 ? next[0] : next);
  const named = lines.map(lineName);
  return (
    <div className="gm-lines-box">
      {lines.length === 0 ? (
        <span className="gm-lines-any" title="No line named: one line, which a spectral axis sees as the line of its data, whatever it is">
          any line
        </span>
      ) : (
        lines.map((line, i) => (
          <span key={i} className="gm-line" title={`${rests.get(lineName(line)) ?? 'A line of the configuration'}${i === 0 ? ' · its flux from the density' : ' · a ratio of flux to the first'}`}>
            {lineName(line)}
            <button type="button" className="gm-x" aria-label={`Remove the line ${lineName(line)}`} onClick={() => set(lines.filter((_, j) => j !== i))}>
              ×
            </button>
          </span>
        ))
      )}
      <DropMenu
        label="Add a line"
        width={260}
        entries={catalogue.filter((l) => !named.includes(l.name)).map((l) => ({ label: l.name, description: l.rest, onClick: () => set([...lines, l.name]) }))}
        target={
          <button type="button" className="gm-lines-add" aria-label="Add a line" title="Name a line of the catalogue">
            +
          </button>
        }
      />
    </div>
  );
}

function numberOr(value: unknown): number | undefined {
  return typeof value === 'number' ? value : undefined;
}

function omit(options: Options, key: string): Options {
  const { [key]: _, ...rest } = options;
  return rest;
}

function omitKeys(options: Options, keys: Set<string>): Options {
  return Object.fromEntries(Object.entries(options).filter(([key]) => !keys.has(key)));
}

// The rings (or shells) of a component in a few words: how many and to
// what radius
function ringsText(component: Options, value: unknown): string {
  const radii = ringRadii(value);
  const max = radii.length ? radii[radii.length - 1] : 0;
  return `${radii.length} ${ringUnit(component)} · 0–${Number(max.toPrecision(4))}″`;
}
