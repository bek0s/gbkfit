// The model of a galaxy, as its sheet shows it (see ui/sheet/pieces and
// ui/field/fields): the galaxy as a whole (its distance and its
// redshift, rows), its mass (its gravity, and a piece each part) and
// its components (a piece each). A piece is a line (its name and type,
// and in its tooltip what it is in a few words) that a click unfolds,
// as many as wanted, kept as the page is reloaded. An unfolded
// component is in sections in the order of its configuration (its
// geometry, its traits, its light, its physics), each under a quiet
// caption, of items (its parts: e.g. its frame, its velocity) that
// fold, each a line (its title, and what it has in a few words; which
// are open is remembered), and rows of single settings. Every row is on
// the grid of the sheet: what it is with its unit, its value (one
// column for the whole sheet), its slider. A problem marks where it is,
// the piece, item or row of its option (see Problems), and the counter
// in the head of the screen lists them.
import { Fragment, useCallback, useRef, useState, type ReactNode } from 'react';
import {
  componentName,
  componentsOf,
  lineList,
  lineName,
  ringRadii,
  roundStep,
} from '@/entities/galaxy/components';
import type { MassScale } from '@/entities/galaxy/massScales';
import {
  familyOfOption,
  HEAD_OPTIONS,
  nameBase,
  partsOfType,
  referencesOf,
  ringUnit,
  settingsOfType,
  withReferencesRenamed,
  type ComponentTypes,
  type PartInfo,
} from '@/entities/galaxy/parts';
import {
  asList,
  asOneOrList,
  choicesOf,
  freshName,
  getAt,
  isObject,
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  requiredOf,
  restOf,
  retyped,
  setAt,
  startOf,
  startsWith,
  titled,
  typesOf,
  withinBounds,
  type Defs,
  type Options,
  type Path,
  type Schema,
  type TypeChoice,
} from '@/entities/library/schema';
import { ownedBy, settingOf, type Param } from '@/entities/parameter/params';
import { useProjectBands } from '@/features/options/Bands';
import { NamePicker, OptionRow, OptionRows, type RowsContext } from '@/features/options/OptionRows';
import { SchemaForm } from '@/features/options/SchemaForm';
import { MassScales } from '@/features/parameters/MassScales';
import { useComponentTypes, useLines } from '@/shared/api/queries';
import { ofWorkspace } from '@/shared/api/workspace';
import { inSentence, significant } from '@/shared/lib/format';
import { useRemembered } from '@/shared/lib/remember';
import { lengthText } from '@/shared/map/SkyMarks';
import { Chip, Close, Tag } from '@/shared/ui/button/buttons';
import { ChoiceBox, NumberInput, Row, TextBox } from '@/shared/ui/field/fields';
import { DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';
import { AddButton, AddMenu, FoldAll, NameText, PieceHead } from '@/shared/ui/sheet/pieces';
import { ProblemField } from '@/shared/ui/state/Problems';
import type { DescribedState, EditHow, GalaxyDraft } from '../useGalaxyDraft';
import { DirectionMark } from './Marks';
import { knownText, ParamLine, paramText, type NumbersContext } from './Numbers';

interface Ctx extends NumbersContext {
  defs: Defs | undefined;
  types: ComponentTypes | undefined;
  project: string;
  set: (path: Path, value: unknown, how?: EditHow) => void;
  // The length of an arcsec at the distance of the galaxy (kpc), if known
  kpcPerArcsec: number | null;
  // The scales of the components of its mass
  masses: MassScale[];
  folds: Folds;
  // What keeps a line where it is in its pane as what is around it opens
  // or closes (see useKeptInPlace)
  keep: (line: HTMLElement) => void;
  // The row open (of a parameter, by its name: what sets one of several
  // values, or a tie), one at a time; what opens a row, or closes it if it
  // is open
  row: string | null;
  onRow: (name: string) => void;
  // The context of the rows of options (see OptionRows): the names of
  // the components and of the parts of the mass, which options name, and
  // 'auto' of a number left at none; null until the schema is read
  rows: RowsContext | null;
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
  const [open, setOpen] = useRemembered<Record<string, string[]>>(
    ofWorkspace(`galaxy-folds:${project}/${galaxy}`),
    {},
  );
  return {
    isOpen: (owner, item) => open[owner]?.includes(item) ?? false,
    set: (owner, items, on) =>
      setOpen((all) => {
        const others = (all[owner] ?? []).filter((item) => !items.includes(item));
        return { ...all, [owner]: on ? [...others, ...items] : others };
      }),
    rename: (from, to) =>
      setOpen(({ [from]: moved, ...rest }) => (moved ? { ...rest, [to]: moved } : rest)),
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
function removedFrom(list: Path, index: number) {
  return (owner: Path): Path | null => {
    if (!startsWith(owner, list) || typeof owner[list.length] !== 'number') return owner;
    const at = owner[list.length] as number;
    if (at === index) return null;
    return at > index ? [...list, at - 1, ...owner.slice(list.length + 1)] : owner;
  };
}

// Every path as it is (an edit that renames what owns parameters, e.g. a
// component renamed, without moving it)
const inPlace = (owner: Path): Path => owner;

interface ModelProps {
  draft: GalaxyDraft;
  project: string;
  // The name of the galaxy (what the sheet remembers is its own)
  galaxy: string;
  field: number;
  // The scales of the components of its mass
  masses: MassScale[];
  // The colours of the components and of the parts of the mass (tokens)
  colours: string[];
  massColours: string[];
  // The pieces unfolded, by their keys (a component's name, see massKey),
  // in the order they were
  open: string[];
  onOpen: (change: (open: string[]) => string[]) => void;
  isolated: string | null;
  onIsolate: (name: string | null) => void;
}

export function Model({
  draft,
  project,
  galaxy,
  field,
  masses,
  colours,
  massColours,
  open,
  onOpen,
  isolated,
  onIsolate,
}: ModelProps) {
  const types = useComponentTypes().data as ComponentTypes | undefined;
  const options = draft.state?.options ?? {};
  const components = componentsOf(options);
  const mass = asList(options.mass);
  const set = (path: Path, value: unknown, how?: EditHow) =>
    draft.edit((s) => ({ ...s, options: setAt(s.options, path, value) }), how);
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
    kpcPerArcsec: kpcPerArcsecOf({
      params: draft.params,
      properties: draft.state?.properties ?? {},
      kpcPerArcsec: draft.kpcPerArcsec,
    }),
    masses,
    folds,
    keep,
    row,
    onRow: (name) => setRow((r) => (r === name ? null : name)),
    // (the options of a galaxy name no blocks of the project)
    rows: draft.defs
      ? { defs: draft.defs, project, blocks: {}, parts: namesOf(options), none: 'auto' }
      : null,
  };
  // (a piece folded or unfolded, kept where it is)
  const fold = (key: string, line: HTMLElement) => {
    keep(line);
    onOpen((o) => (o.includes(key) ? o.filter((k) => k !== key) : [...o, key]));
  };
  // (what the sheet shows of a piece, as its key is replaced, or gone)
  const rekey = (from: string, to: string | null) =>
    onOpen((o) => o.flatMap((k) => (k !== from ? [k] : to === null ? [] : [to])));
  // (a piece added or copied: unfolded)
  const show = (key: string) => onOpen((o) => [...o.filter((k) => k !== key), key]);

  const addComponent = (type: string) => {
    // (several components are all named: one without a name is named
    // after its type, and its parameters with it)
    const named = components.map((c, i) =>
      typeof c.name === 'string' && c.name
        ? c
        : {
            ...c,
            name: freshName(
              components.map((o) => o.name),
              c.type ? nameBase(String(c.type)) : `component${i + 1}`,
            ),
          },
    );
    const added = {
      ...startOf(draft.defs, 'component', type),
      name: freshName(
        named.map((c) => c.name),
        nameBase(type),
      ),
    };
    draft.edit((s) => ({ ...s, options: { ...s.options, components: [...named, added] } }), {
      moved: inPlace,
    });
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
    const extra = Object.fromEntries(
      Object.entries(refs)
        .filter(([, what]) => what === 'components')
        .map(([key]) => [
          key,
          follow ? componentName(follow, components.indexOf(follow)) : undefined,
        ]),
    );
    const names = mass.map((m) => m.name);
    const name = freshName(
      names,
      typeof extra.component === 'string' && !names.includes(extra.component)
        ? extra.component
        : nameBase(type),
    );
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
  const componentEntries: MenuEntry[] = [
    ...new Set(Object.values(types ?? {}).map((t) => t.role)),
  ].flatMap((role) => {
    const of = Object.entries(types!).filter(([, t]) => t.role === role);
    const title = of[0][1].role_title;
    return [
      { section: title, tone: roleTone(role) },
      ...of.map(([type, t]) => ({
        label: t.shape_title,
        description: titled(draft.defs, 'component', type).description,
        picture: <RoleTag role={role} title={title} />,
        onClick: () => addComponent(type),
      })),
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
            Mass {mass.length > 0 && <span className="sh-count">{mass.length}</span>}
            <span className="sh-acts">
              {foldAll('part of the mass', massKeys)}
              <AddMenu
                label="Add a part of the mass"
                width={320}
                entries={massTypes.map((t) => ({
                  label: t.label,
                  description: t.description,
                  onClick: () => addMass(t.value),
                }))}
              />
            </span>
          </h3>
        </ProblemField>
        <GravityRows ctx={ctx} />
        {mass.length > 0 && components.length > 0 && (
          <MovedByMass draft={draft} components={components} />
        )}
        {mass.length === 0 ? (
          <p className="sh-note">No mass yet</p>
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
                onFold={(line) => fold(massKeys[i], line)}
                onRekey={rekey}
              />
            ))}
          </div>
        )}
      </section>

      <section className="sh-block">
        <ProblemField path={['components']} label="Components">
          <h3 className="sh-head">
            Components{' '}
            {components.length > 0 && <span className="sh-count">{components.length}</span>}
            <span className="sh-acts">
              {foldAll('component', componentKeys)}
              <AddMenu label="Add a component" width={320} entries={componentEntries} filters />
            </span>
          </h3>
        </ProblemField>
        {components.length === 0 ? (
          <p className="sh-note">No components yet</p>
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
                onFold={(line) => fold(componentKeys[i], line)}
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
    const roomFor = (scroll: number) =>
      scroll > 0
        ? Math.max(0, scroll + pane.clientHeight - (pane.scrollHeight - spacer.offsetHeight))
        : 0;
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
export function kpcPerArcsecOf(galaxy: Omit<DescribedState, 'options'>): number | null {
  const param = galaxy.params.find((p) => p.owner.length === 1 && p.owner[0] === 'distance');
  if (!param) return galaxy.kpcPerArcsec;
  if (param.unit !== 'Mpc') return null;
  const setting = settingOf(galaxy.properties, param);
  const mpc = setting.kind === 'fixed' || setting.kind === 'free' ? setting.values[0] : undefined;
  return typeof mpc === 'number' && mpc > 0 ? (mpc * 1000 * Math.PI) / 648000 : null;
}

// ---------------------------------------------------------------------
// The galaxy as a whole

// The galaxy as a whole: its distance (its kind, a choice, and its
// parameter, if it is one; the length of an arcsec there, if it is known,
// in the head) and its redshift
function GalaxyBlock({ ctx }: { ctx: Ctx }) {
  const { defs, options, params, set } = ctx;
  const distance = isObject(options.distance) ? options.distance : null;
  const distanceType = String(distance?.type ?? '');
  const z = typeof options.redshift === 'number' ? options.redshift : undefined;
  const properties = (defs?.Galaxy as Schema | undefined)?.properties as
    Record<string, Schema> | undefined;
  // (of the bounds of the library: e.g. blueshifts, above -1)
  const redshift = properties?.redshift;
  const redshiftValid = (v: number) =>
    withinBounds(
      v,
      redshift
        ? ((redshift.anyOf as Schema[] | undefined) ?? [redshift]).filter(
            (b) => b.type === 'number',
          )
        : [],
    );
  return (
    <section className="sh-block">
      {/* (the home of the problems of no other place) */}
      <ProblemField path={[]} label="Galaxy">
        <h3 className="sh-head">
          Galaxy{' '}
          {ctx.kpcPerArcsec !== null && (
            <span className="sh-count">1″ = {lengthText(ctx.kpcPerArcsec, 3)}</span>
          )}
        </h3>
      </ProblemField>
      <div className="sh-rows">
        <ProblemField path={['distance']} label="Distance">
          <Row
            title="Distance"
            titleProps={{ title: optionAbout(properties?.distance, 'distance') }}
            box={
              <TypePick
                items={typesOf(defs, 'distance')}
                value={distanceType}
                none="None"
                label="The distance of the galaxy"
                onChange={(type) =>
                  set(
                    ['distance'],
                    type === '' ? undefined : retyped(defs, 'distance', distance, type),
                  )
                }
              />
            }
          />
          <ParamRows ctx={ctx} owned={ownedBy(params, ['distance'])} rings={null} />
        </ProblemField>
        <ProblemField path={['redshift']} label="Redshift">
          <Row
            title="Redshift"
            titleProps={{
              title: 'The redshift of the galaxy: of its lines, and the dimming of its light',
            }}
            box={
              <NumberInput
                value={z}
                label="The redshift of the galaxy"
                placeholder="0"
                valid={redshiftValid}
                onChange={(v) => set(['redshift'], v !== 0 ? v : undefined)}
                onClear={() => set(['redshift'], undefined)}
              />
            }
          />
        </ProblemField>
      </div>
    </section>
  );
}

// The components that the mass moves, by name (once the library has
// described the galaxy): the others turn as their own traits say
function MovedByMass({ draft, components }: { draft: GalaxyDraft; components: Options[] }) {
  const moved = draft.movedByMass;
  if (moved === null) return null;
  return (
    <Row
      title="Components it moves"
      titleProps={{
        title: `Those of the velocity “${titled(draft.defs, 'vpt', 'mass').label}”, or that move by the Jeans equations or orbits: the others move as their own velocity says`,
      }}
      box={
        <span className="gm-words">
          {moved.map((i) => componentName(components[i], i)).join(', ') || 'none'}
        </span>
      }
    />
  );
}

// The gravity of the galaxy (how its mass moves what it holds): its kind,
// a choice, and its parameters and options (Newton's has none)
function GravityRows({ ctx }: { ctx: Ctx }) {
  const { defs, options, params, set } = ctx;
  const gravity = isObject(options.gravity) ? options.gravity : { type: 'newton' };
  const keys = Object.keys(propertiesOfType(defs, gravity.type, 'gravity')).filter(
    (key) => key !== 'type',
  );
  return (
    <ProblemField path={['gravity']} label="Gravity" className="sh-rows">
      <Row
        title="Gravity"
        titleProps={{ title: 'The gravity of the mass (gravity)' }}
        box={
          <TypePick
            items={typesOf(defs, 'gravity')}
            value={String(gravity.type)}
            label="The gravity of the galaxy"
            onChange={(type) =>
              set(
                ['gravity'],
                type === 'newton' ? undefined : retyped(defs, 'gravity', gravity, type),
              )
            }
          />
        }
      />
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
  onFold,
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
  onFold: (line: HTMLElement) => void;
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
        return {
          ...s,
          options:
            typeof old === 'string'
              ? withReferencesRenamed(defs, named, 'components', old, to)
              : named,
        };
      },
      { moved: inPlace },
    );
  };
  const duplicate = () => {
    // (two components need names: one without a name is named after its
    // type, as one is added, and its parameters, of no prefix, with it)
    const named = typeof component.name === 'string' && component.name ? component.name : null;
    const ownName =
      named ??
      freshName(
        components.map((c) => c.name),
        component.type ? nameBase(String(component.type)) : `component${index + 1}`,
      );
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
          if (p.name.startsWith(prefix) && p.name in s.properties)
            properties[`${copyName}_${p.name.slice(prefix.length)}`] = s.properties[p.name];
        }
        const own = { ...list[index], name: ownName };
        return {
          options: {
            ...s.options,
            components: [
              ...list.slice(0, index),
              own,
              { ...structuredClone(component), name: copyName },
              ...list.slice(index + 1),
            ],
          },
          properties,
        };
      },
      // (those after it, a place on)
      {
        moved: (owner) =>
          owner[0] === 'components' && typeof owner[1] === 'number' && owner[1] > index
            ? ['components', owner[1] + 1, ...owner.slice(2)]
            : owner,
      },
    );
    onShow(copyName);
  };
  const remove = () => {
    if (isolated) onIsolate(null);
    set(base, undefined, { moved: removedFrom(['components'], index) });
    onRekey(name, null);
  };
  return (
    <div
      className="sh-piece"
      data-open={open || undefined}
      style={{ ['--piece' as string]: `var(--${colour})` }}
    >
      <ProblemField path={base} label={name}>
        <PieceHead
          kind="component"
          name={name}
          type={typeWords(defs, 'component', component.type)}
          about={glanceOf(ctx, component, parts)}
          open={open}
          onFold={onFold}
          onRename={rename}
          menu={[
            ...(components.length > 1 || isolated
              ? [
                  {
                    label: isolated ? 'Show all in the views' : 'Show it alone in the views',
                    onClick: () => onIsolate(isolated ? null : name),
                  },
                ]
              : []),
            { label: 'Duplicate', onClick: duplicate },
            { label: 'Remove', onClick: remove },
          ]}
          menuTitle="Rename, show alone, duplicate, remove"
        />
      </ProblemField>
      {open && (
        <div className="sh-piece-body">
          <ComponentBody
            ctx={ctx}
            index={index}
            component={component}
            parts={parts}
            rings={radii.length ? radii : null}
          />
        </div>
      )}
    </div>
  );
}

// The type of an item of a family within a sentence, by its title (e.g.
// 'exponential', 'NFW halo', 'uniform per ring')
function typeWords(defs: Defs | undefined, family: string, type: unknown): string {
  return inSentence(titled(defs, family, String(type)).label).replace(
    / \(per ring\)$/,
    ' per ring',
  );
}

// A component in a few words, a line each of what it has: its rings, its
// lines or bands, and its parts
function glanceOf(ctx: Ctx, component: Options, parts: PartInfo[]): string {
  const names = lineList(component.lines ?? component.bands).map(lineName);
  return [
    ...(ringRadii(component.rnodes).length > 0
      ? [`Radii: ${ringsText(ctx, component.rnodes)}`]
      : []),
    ...(names.length > 0
      ? [`${component.bands === undefined ? 'Lines' : 'Bands'}: ${names.join(', ')}`]
      : []),
    ...parts
      .filter((part) => part.family !== null && asList(component[part.option]).length > 0)
      .map((part) => `${part.title}: ${itemsText(ctx.defs, part, component)}`),
  ].join('\n');
}

// The items of a part of a component (or of what holds it) in words: their
// types, the directions they are along, and their heights (one of each, or
// one that they share), e.g. 'arctan, tangential; uniform, radial'
function itemsText(defs: Defs | undefined, part: PartInfo, holder: Options): string {
  const items = asList(holder[part.option]);
  const given = part.heights ? holder[part.heights.option] : undefined;
  const isShared = items.length > 1 && isObject(given);
  const heights = asHeights(given);
  const heightWords = (height: unknown) =>
    isObject(height) ? [`${typeWords(defs, part.heights!.family!, height.type)} in height`] : [];
  const each = items.map((item, i) =>
    [
      typeWords(defs, part.family!, item.type),
      ...(typeof item.direction === 'string' ? [directionWords(defs, part.family!, item)] : []),
      ...(isShared ? [] : heightWords(heights[i])),
    ].join(', '),
  );
  return [each.join('; '), ...(isShared ? heightWords(given) : [])].join(', ');
}

// The heights of the items of a part, as a list (null: none): one for
// each, or the one that they share
function asHeights(given: unknown): unknown[] {
  return Array.isArray(given) ? given : given === undefined || given === null ? [] : [given];
}

// The direction of a trait within a sentence (e.g. 'tangential')
function directionWords(defs: Defs | undefined, family: string, item: Options): string {
  const choice = choicesOf(propertiesOf(memberOf(defs, family, item.type)).direction)?.find(
    (c) => c.value === item.direction,
  );
  return inSentence((choice?.title ?? String(item.direction)).split(',')[0]);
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
// interpolation, the sides of a cone; and those that give each ring its own
// centre or orientation, with its frame, if it has one
const RING_OPTIONS = ['sides', 'rstep', 'interp', 'loose', 'tilted'];
const FRAME_OPTIONS = ['loose', 'tilted'];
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
  return part.title.toLowerCase() === title.toLowerCase()
    ? part.option.charAt(0).toUpperCase() + part.option.slice(1)
    : part.title;
}

// The keys of a part in the configuration, for the tooltip of its title;
// none if they only say its title again (e.g. 'opacity', or 'equilibrium'
// of 'Dispersion from equilibrium')
function keysOf(title: string, keys: string[]): string | null {
  const plain = (text: string) => ` ${text.toLowerCase().replace(/_/g, ' ')} `;
  return keys.length === 1 && plain(title).includes(plain(keys[0])) ? null : keys.join(' · ');
}

// What a setting is, for its tooltip: its description, and its key in the
// configuration
function about(description: unknown, key: string): string {
  return typeof description === 'string' ? `${description} (${key})` : key;
}

// An item of a piece: its line (its chevron, its title and what it has in
// a few words; its values, if they are given, in its tooltip), which folds
// or unfolds it; unfolded, its rows under it, and at their foot what adds
// to it. Its line is the home of the problems of its option (its path), if
// it has one, and of another shown in it (e.g. the heights of its traits).
function Group({
  title,
  keys,
  description,
  add,
  path,
  other,
  fold,
  summary,
  values,
  children,
}: {
  title: string;
  keys?: string | null;
  description?: string;
  add?: ReactNode;
  path?: Path;
  other?: Path;
  fold: Fold;
  summary: string;
  values?: string;
  children: ReactNode;
}) {
  const head = (
    <button
      type="button"
      className="gm-item-head"
      aria-expanded={fold.open}
      title={[!fold.open && (values || summary), 'Alt: every item'].filter(Boolean).join('\n')}
      onClick={(event) => fold.toggle(event.currentTarget, event.altKey)}
    >
      <svg className="sh-chev" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M6 4l4 4-4 4" />
      </svg>
      <b title={[description, keys].filter(Boolean).join('\n') || undefined}>{title}</b>
      <span className="gm-item-sum">{summary}</span>
    </button>
  );
  return (
    <div className="gm-item" data-open={fold.open || undefined}>
      {path ? (
        <ProblemField path={path} catches={other} label={title}>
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
function ParamRows({
  ctx,
  owned,
  rings,
  limit,
}: {
  ctx: Ctx;
  owned: Param[];
  rings: number[] | null;
  limit?: number;
}) {
  return (
    <>
      {owned.map((param) => (
        <ParamLine
          key={param.name}
          ctx={ctx}
          param={param}
          rings={rings}
          limit={limit}
          open={ctx.row === param.name}
          onOpen={() => ctx.onRow(param.name)}
        />
      ))}
    </>
  );
}

function ComponentBody({
  ctx,
  index,
  component,
  parts,
  rings,
}: {
  ctx: Ctx;
  index: number;
  component: Options;
  parts: PartInfo[];
  rings: number[] | null;
}) {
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
  const placed = new Set([
    ...ringOptions,
    ...extent,
    ...motionOptions,
    ...lightOptions,
    'rnodes',
    'fluid',
  ]);
  const others = settings.filter((key) => !placed.has(key));
  // (a value per ring of its centre or its orientation: with its frame,
  // if it has one)
  const frameOptions =
    frame.length > 0 ? ringOptions.filter((key) => FRAME_OPTIONS.includes(key)) : [];
  const ringLines = ringOptions.filter((key) => !frameOptions.includes(key));
  const foldOf = foldsOf(ctx, componentName(component, index));
  // (the section of its light; of dust, its dust, which emits none)
  const dust = types?.[String(component.type)]?.role === 'dust';
  const sectionTitle = (s: { key: Section; title: string }) =>
    s.key === 'light' && dust ? 'Dust' : s.title;

  const groups: Record<Section, ReactNode[]> = { geometry: [], traits: [], light: [], physics: [] };
  const feet: Record<Section, ReactNode[]> = { geometry: [], traits: [], light: [], physics: [] };
  const nodesPart = parts.find((p) => p.def === 'Nodes');
  if (nodesPart)
    groups.geometry.push(
      <RingsGroup
        key="rings"
        ctx={ctx}
        component={component}
        base={base}
        option={nodesPart.option}
        title={nodesPart.title}
        keys={ringLines}
        fold={foldOf(nodesPart.option)}
      />,
    );
  for (const key of extent) {
    groups.geometry.push(
      <OptionLine
        key={key}
        ctx={ctx}
        owner={component}
        base={base}
        option={key}
        note={
          typeof component[key] === 'number' &&
          ctx.kpcPerArcsec !== null &&
          `${significant(component[key] * ctx.kpcPerArcsec, 3)} kpc`
        }
      />,
    );
  }
  if (frame.length > 0) {
    groups.geometry.push(
      <Group
        key="frame"
        title="Frame"
        description="Its centre, orientation and systemic velocity, and its other parameters of its own"
        fold={foldOf('frame')}
        summary={frameText(ctx, frame)}
        values={frame.map((p) => paramText(ctx, p)).join(' · ')}
      >
        <ParamRows ctx={ctx} owned={frame} rings={rings} />
        {frameOptions.map((key) => (
          <OptionLine key={key} ctx={ctx} owner={component} base={base} option={key} />
        ))}
      </Group>,
    );
  }
  // (the nodes of a spheroid: a setting, not a part, which its profile
  // and its traits take; the library says when nothing takes them)
  if (!nodesPart && settings.includes('rnodes')) {
    groups.geometry.push(
      <RingsGroup
        key="nodes"
        ctx={ctx}
        component={component}
        base={base}
        option="rnodes"
        title={optionTitle(
          propertiesOf(memberOf(defs, 'component', component.type)).rnodes,
          'rnodes',
        )}
        keys={ringLines}
        fold={foldOf('rnodes')}
      />,
    );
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
        summary={
          [
            ...motionParts.filter(has).map((part) => itemsText(defs, part, component)),
            ...motionOptions
              .filter((key) => component[key] !== undefined)
              .map((key) => optionText(ctx, component, key)),
          ].join(', ') || BY_DEFAULT
        }
        values={[...partParams, ...motion].map((p) => paramText(ctx, p)).join(' · ')}
      >
        {motionParts.map((part) => (
          <SingleLine
            key={part.option}
            ctx={ctx}
            part={part}
            path={[...base, part.option]}
            rings={rings}
          />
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
      if (has(part) || !part.optional)
        groups.traits.push(
          <TraitGroup
            key={part.option}
            ctx={ctx}
            part={part}
            base={base}
            rings={rings}
            fold={foldOf(part.option)}
          />,
        );
      else {
        feet.traits.push(
          <AddPart key={part.option} ctx={ctx} part={part} base={base} onAdded={shown} />,
        );
      }
    } else if (part.option === 'lines' || part.option === 'bands') {
      // (its lines or bands, the ratios of their fluxes under them, and
      // the unit of its light)
      const box =
        part.option === 'lines' ? (
          <LinesLine lines={component.lines} onChange={(next) => ctx.set(path, next)} />
        ) : (
          <BandsLine
            project={ctx.project}
            bands={component.bands}
            onChange={(next) => ctx.set(path, next)}
          />
        );
      groups.light.push(
        <Fragment key={part.option}>
          <Row
            title={part.title}
            titleProps={{ title: about(part.description, part.option) }}
            box={box}
          />
          <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} />
          {lightOptions.map((key) => (
            <TextLine
              key={key}
              ctx={ctx}
              owner={component}
              base={base}
              option={key}
              placeholder="of the data"
            />
          ))}
        </Fragment>,
      );
    } else if (part.option === 'self_absorption') {
      groups.light.push(
        <SelfAbsorption
          key={part.option}
          ctx={ctx}
          part={part}
          parts={parts}
          base={base}
          component={component}
          rings={rings}
          foldOf={foldOf}
        />,
      );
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
          add={
            has(part) ? undefined : <AddPart ctx={ctx} part={part} base={base} onAdded={shown} />
          }
          fold={foldOf(part.option)}
          summary={
            !has(part) ? 'none' : part.family === null ? 'on' : itemsText(defs, part, component)
          }
        >
          {part.family !== null && has(part) && (
            <OneItem
              ctx={ctx}
              part={part}
              path={path}
              rings={rings}
              onRemove={removable ? () => ctx.set(path, undefined) : undefined}
            />
          )}
          {part.family === null && has(part) && (
            <ObjectItem
              ctx={ctx}
              part={part}
              path={path}
              onRemove={removable ? () => ctx.set(path, undefined) : undefined}
            />
          )}
        </Group>,
      );
    } else
      groups[section].push(
        <SingleLine key={part.option} ctx={ctx} part={part} path={path} rings={rings} />,
      );
  }
  if (shining.length > 0)
    groups.light.unshift(<ParamRows key="own" ctx={ctx} owned={shining} rings={rings} />);
  if (settings.includes('fluid'))
    groups.physics.push(<FluidLine key="fluid" ctx={ctx} component={component} base={base} />);
  if (others.length > 0) {
    groups.geometry.push(
      <Group
        key="others"
        title="More options"
        keys={others.join(' · ')}
        fold={foldOf('others')}
        summary={optionsText(ctx, component, others)}
      >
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

// What says that nothing of an item is set
const BY_DEFAULT = 'by default';

// An option of a component (or of what else of a family) in a few words: its
// choice (e.g. 'spheres'), or its title and its value
function optionText(ctx: Ctx, owner: Options, key: string, family = 'component'): string {
  const node = propertiesOfType(ctx.defs, owner.type, family)[key];
  const value = owner[key];
  const choice = choicesOf(node)?.find((c) => c.value === value);
  if (choice) return inSentence(choice.title);
  const title = inSentence(optionTitle(node, key));
  if (typeof value === 'boolean') return value ? title : `no ${title}`;
  return isObject(value) || Array.isArray(value) ? title : `${title} ${String(value)}`;
}

// Those of some options that are set, in a few words
function optionsText(ctx: Ctx, owner: Options, keys: string[], family = 'component'): string {
  return (
    keys
      .filter((key) => owner[key] !== undefined)
      .map((key) => optionText(ctx, owner, key, family))
      .join(', ') || BY_DEFAULT
  );
}

// The frame of a component in a few words: how it is turned, or, of one
// that is not (e.g. a point), where it is
function frameText(ctx: Ctx, params: Param[]): string {
  const words = (key: string, text: (value: string) => string) => {
    const param = params.find((p) => isOfKey(p, key));
    const value = param && knownText(ctx, param);
    return value ? [text(value)] : [];
  };
  const turned = [
    ...words('incl', (value) => `${value} inclined`),
    ...words('posa', (value) => `${value} on the sky`),
    ...words('wall', (value) => `walls at ${value} of the axis`),
  ];
  const place = [...words('xpos', (value) => value), ...words('ypos', (value) => value)];
  return turned.length > 0 ? turned.join(', ') : place.length > 0 ? `at ${place.join(', ')}` : '';
}

// The rings of a component (or its shells, or the nodes of a spheroid,
// radii on its midplane): an item of how many, to what radius, which
// unfolds into how they are given, and a row for each of their options.
// Nodes a component can be without (a spheroid's: by default, 0 and its
// largest radius) can be added and removed.
function RingsGroup({
  ctx,
  component,
  base,
  option,
  title,
  keys,
  fold,
}: {
  ctx: Ctx;
  component: Options;
  base: Path;
  option: string;
  title: string;
  keys: string[];
  fold: Fold;
}) {
  const { defs, set } = ctx;
  const path = [...base, option];
  const value = component[option];
  const given = value !== undefined && value !== null;
  const required = requiredOf(memberOf(defs, 'component', component.type)).includes(option);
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
      summary={given ? ringsText(ctx, value) : 'at 0 and its largest radius'}
      add={
        !given && !required ? <AddButton what={ringUnit(component)} onClick={start} /> : undefined
      }
    >
      {given && (
        <RingsRows
          unit={ringUnit(component)}
          value={value}
          onChange={(next) => set(path, next)}
          onRemove={required ? undefined : () => set(path, undefined)}
        />
      )}
      {keys.map((key) => (
        <OptionLine key={key} ctx={ctx} owner={component} base={base} option={key} />
      ))}
    </Group>
  );
}

// Options of an item (e.g. of a component, of the gravity) that no part
// takes (e.g. the file of particles): a row each those that can be, the
// others as a form
function OtherOptions({
  ctx,
  owner,
  family = 'component',
  base,
  keys,
}: {
  ctx: Ctx;
  owner: Options;
  family?: string;
  base: Path;
  keys: string[];
}) {
  const { defs, set, project } = ctx;
  const properties = propertiesOfType(defs, owner.type, family);
  const simple = keys.filter((key) => lineable(properties[key] ?? {}));
  const rest = keys.filter((key) => !simple.includes(key));
  const node =
    rest.length > 0
      ? restOf(
          defs,
          memberOf(defs, family, owner.type),
          new Set(Object.keys(properties).filter((key) => !rest.includes(key))),
        )
      : null;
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
            value={Object.fromEntries(
              rest.filter((key) => owner[key] !== undefined).map((key) => [key, owner[key]]),
            )}
            onChange={(next) =>
              set(base, { ...omitKeys(owner, new Set(rest)), ...next }, { moved: inPlace })
            }
          />
        </div>
      )}
    </>
  );
}

// Whether an option can be set in a row of its own (see OptionLine): a
// yes or no, a choice of a few, a name, a short text, or a number
function lineable(node: Schema): boolean {
  if (
    node.type === 'boolean' ||
    choicesOf(node) ||
    typeof node.references === 'string' ||
    isText(node)
  )
    return true;
  const branches = ((node.anyOf as Schema[] | undefined) ?? [node]).filter(
    (b) => b.type !== 'null',
  );
  return branches.length === 1 && (branches[0].type === 'number' || branches[0].type === 'integer');
}

// What adds a part that a component does not have (e.g. '+ Add selection'):
// of one type, at once; else its types to choose from
function AddPart({
  ctx,
  part,
  base,
  onAdded,
}: {
  ctx: Ctx;
  part: PartInfo;
  base: Path;
  onAdded?: () => void;
}) {
  const { defs } = ctx;
  const title = about(part.description, part.option);
  const set = (value: unknown) => {
    ctx.set([...base, part.option], value);
    onAdded?.();
  };
  if (part.family === null)
    return (
      <AddButton what={itemWord(part)} title={title} onClick={() => set(startOfPart(defs, part))} />
    );
  const family = part.family;
  return (
    <AddTyped
      part={part}
      types={typesOf(defs, family, part.types)}
      title={title}
      onAdd={(type) => set(withDirection(startOf(defs, family, type), part))}
    />
  );
}

// What adds an item to a part, of one of its types: at once, if it has one
function AddTyped({
  part,
  types,
  title,
  onAdd,
}: {
  part: PartInfo;
  types: TypeChoice[];
  title?: string;
  onAdd: (type: string) => void;
}) {
  const what = itemWord(part);
  if (types.length === 1)
    return (
      <AddButton
        what={what}
        title={title ?? types[0].description}
        onClick={() => onAdd(types[0].value)}
      />
    );
  return (
    <DropMenu
      label={`Add ${what}`}
      width={300}
      entries={types.map((t) => ({
        label: t.label,
        description: t.description,
        onClick: () => onAdd(t.value),
      }))}
      target={<AddButton what={what} title={title} />}
    />
  );
}

// An item of a part within a sentence (e.g. 'selection', of 'Selections')
function itemWord(part: PartInfo): string {
  const title = inSentence(part.title);
  return part.many ? title.replace(/s$/, '') : title;
}

// The start of a part of options of its own (e.g. the clouds of a disk): its
// example (see the library's start_config)
function startOfPart(defs: Defs | undefined, part: PartInfo): Options {
  const example = part.def ? (defs?.[part.def]?.examples as unknown[] | undefined)?.[0] : undefined;
  return isObject(example) ? example : {};
}

// A new trait along a direction the component takes (its start's, if it
// takes it; else the first)
function withDirection(item: Options, part: PartInfo): Options {
  if (
    !part.directions ||
    typeof item.direction !== 'string' ||
    part.directions.includes(item.direction)
  )
    return item;
  return { ...item, direction: part.directions[0] };
}

// The options of a type of a family (by default, of components), by key
function propertiesOfType(
  defs: Defs | undefined,
  type: unknown,
  family = 'component',
): Record<string, Schema> {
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
function OptionLine({
  ctx,
  owner,
  family = 'component',
  base,
  option,
  note,
}: {
  ctx: Ctx;
  owner: Options;
  family?: string;
  base: Path;
  option: string;
  note?: ReactNode;
}) {
  if (!ctx.rows) return null;
  const node = propertiesOfType(ctx.defs, owner.type, family)[option] ?? {};
  return (
    <OptionRow
      ctx={ctx.rows}
      name={option}
      node={node}
      value={owner[option]}
      path={[...base, option]}
      sub={note}
      onChange={(next) => ctx.set([...base, option], next, { moved: inPlace })}
    />
  );
}

// The options of a member of a family that its rows show (see
// OptionRows), but those set otherwise (without): those it must be given
// first, then the others, in their order
function optionsOf(
  defs: Defs | undefined,
  member: Schema | undefined,
  without: Set<string>,
): string[] {
  const node = restOf(defs, member, without);
  if (!node) return [];
  const required = (node.required ?? []) as string[];
  return [
    ...required,
    ...Object.keys(node.properties as Record<string, Schema>).filter(
      (key) => !required.includes(key),
    ),
  ];
}

// A single setting of a component (e.g. its pressure support, the
// extinction law of its dust), a row of its own: its title, and in its box
// its type (or none), its options a row each and its parameters under it;
// of options of their own (e.g. clouds), on or off and those options
function SingleLine({
  ctx,
  part,
  path,
  rings,
}: {
  ctx: Ctx;
  part: PartInfo;
  path: Path;
  rings: number[] | null;
}) {
  const { defs, options, params, set } = ctx;
  const value = getAt(options, path);
  const item = isObject(value) ? value : null;
  let pick: ReactNode;
  let rows: ReactNode = null;
  if (part.family === null) {
    pick = (
      <OnOff
        label={part.title}
        description={part.description}
        on={item !== null}
        onChange={(on) => set(path, on ? startOfPart(defs, part) : undefined)}
      />
    );
    if (item && part.def && defs?.[part.def]) {
      const node = defs[part.def];
      rows = ctx.rows && (
        <OptionRows
          ctx={ctx.rows}
          node={node}
          keys={optionsOf(defs, node, new Set())}
          path={path}
          value={item}
          onChange={(next) => set(path, next, { moved: inPlace })}
        />
      );
    }
  } else {
    const family = part.family;
    pick = (
      <TypePick
        items={typesOf(defs, family, part.types)}
        value={String(item?.type ?? '')}
        none={part.optional ? 'None' : undefined}
        label={part.title}
        onChange={(type) => set(path, type === '' ? undefined : retyped(defs, family, item, type))}
      />
    );
    const member = memberOf(defs, family, item?.type);
    if (item) {
      rows = ctx.rows && member && (
        <OptionRows
          ctx={ctx.rows}
          node={member}
          keys={optionsOf(defs, member, new Set(['type']))}
          path={path}
          value={item}
          onChange={(next) => set(path, next, { moved: inPlace })}
        />
      );
    }
  }
  return (
    <>
      <ProblemField path={path} label={part.title}>
        <Row
          title={part.title}
          titleProps={{ title: about(part.description, String(path[path.length - 1])) }}
          box={pick}
        />
      </ProblemField>
      {rows}
      {item && part.family !== null && (
        <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} />
      )}
    </>
  );
}

// A part of options of its own that a component has or not, a choice
function OnOff({
  label,
  description,
  on,
  onChange,
}: {
  label: string;
  description?: string;
  on: boolean;
  onChange: (on: boolean) => void;
}) {
  return (
    <ChoiceBox
      label={label}
      text={on ? 'On' : 'Off'}
      faint={!on}
      entries={[
        { label: 'Off', current: !on, onClick: () => on && onChange(false) },
        { label: 'On', description, current: on, onClick: () => !on && onChange(true) },
      ]}
    />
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
        box={
          <NamePicker
            label={title}
            node={node}
            names={namesOf(options).mass ?? []}
            value={component.fluid}
            none="The disks that follow it"
            onChange={(next) => set(path, next, { moved: inPlace })}
          />
        }
      />
    </ProblemField>
  );
}

// The names of a galaxy that its options can give, by what they name (see
// referencesOf): of its components (those named), and of the parts of its
// mass
type Names = Record<string, string[]>;

function namesOf(options: Options): Names {
  const named = (items: unknown) =>
    asList(items)
      .map((item) => item.name)
      .filter((name): name is string => typeof name === 'string' && name !== '');
  return { components: named(options.components), mass: named(options.mass) };
}

// A list of traits (e.g. the velocity of a disk), an item: the rows of
// each trait, with the height paired with it (or one that they share, after
// them), and at their foot what adds one
function TraitGroup({
  ctx,
  part,
  base,
  rings,
  fold,
}: {
  ctx: Ctx;
  part: PartInfo;
  base: Path;
  rings: number[] | null;
  fold: Fold;
}) {
  const { defs, draft, options } = ctx;
  const family = part.family!;
  const listPath = [...base, part.option];
  const items = asList(getAt(options, listPath));
  const heights = part.heights;
  const hpath = heights ? [...base, heights.option] : null;
  const given = hpath ? getAt(options, hpath) : undefined;
  // (one height trait that every item shares: one alone, of several items;
  // else one for each item)
  const shared =
    !!heights && items.length > 1 && given !== undefined && given !== null && !Array.isArray(given);
  // (the height a new trait starts with: a copy of the last, else the start
  // of the first type the component takes)
  const newHeight = (): Options | null => {
    const last = asList(given).at(-1);
    if (last) return structuredClone(last);
    const first = heights?.family ? typesOf(defs, heights.family, heights.types)[0] : undefined;
    return first ? startOf(defs, heights!.family!, first.value) : null;
  };
  const add = (type: string) => {
    const start = withDirection(
      startOf(
        defs,
        family,
        type,
        items.map((item) => String(item.name ?? '')),
      ),
      part,
    );
    draft.edit((s) => {
      let next = setAt(
        s.options,
        listPath,
        asOneOrList([...asList(getAt(s.options, listPath)), start]) ?? [],
      );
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
      {
        moved: (owner) =>
          moves.reduce<Path | null>((path, move) => (path === null ? null : move(path)), owner),
      },
    );
  };
  // (one height for all: the first given; a height for each, of one they
  // shared: a copy of it each, so that none changes, those that may have
  // none too)
  const share = (one: boolean) =>
    draft.edit((s) => {
      const first = asList(getAt(s.options, hpath!))[0] ?? newHeight();
      return {
        ...s,
        options: setAt(s.options, hpath!, one ? first : items.map(() => structuredClone(first))),
      };
    });
  const types = typesOf(defs, family, part.types);
  // (heights that can be none show where they are given; none given, what
  // gives one to all)
  const hlist = asHeights(given);
  const noHeights = !!heights && heights.nullable && !hlist.some(isObject);
  const shown = (i: number) => !!heights && !shared && (!heights.nullable || isObject(hlist[i]));
  const heightActions =
    heights !== null &&
    hpath !== null &&
    (noHeights || (items.length > 1 && (shared || given !== undefined)));
  return (
    <Group
      title={part.title}
      keys={keysOf(part.title, [part.option, ...(heights ? [heights.option] : [])])}
      description={part.description}
      path={listPath}
      other={hpath ?? undefined}
      fold={fold}
      summary={items.length === 0 ? 'none' : itemsText(defs, part, getAt(options, base) as Options)}
      add={
        <>
          <AddTyped part={part} types={types} onAdd={add} />
          {heightActions &&
            (noHeights ? (
              <AddButton
                what="height"
                title={heights.description}
                onClick={() => ctx.set(hpath, newHeight())}
              />
            ) : (
              <button type="button" className="sh-add" onClick={() => share(!shared)}>
                {shared ? 'A height for each' : 'One height for all'}
              </button>
            ))}
        </>
      }
    >
      {items.map((item, i) => (
        <div key={i} className="gm-trait">
          <ItemLine
            ctx={ctx}
            part={part}
            path={[...listPath, i]}
            item={item}
            rings={rings}
            onRemove={() => remove(i)}
          />
          {shown(i) && (
            <HeightLine
              ctx={ctx}
              part={heights!}
              path={[...hpath!, i]}
              count={items.length}
              rings={rings}
            />
          )}
        </div>
      ))}
      {heights && shared && (
        <div className="gm-trait">
          <HeightLine ctx={ctx} part={heights} path={[...hpath!, 0]} count={1} rings={rings} all />
        </div>
      )}
    </Group>
  );
}

// One item of a family (e.g. the light of a component)
function OneItem({
  ctx,
  part,
  path,
  rings,
  onRemove,
}: {
  ctx: Ctx;
  part: PartInfo;
  path: Path;
  rings: number[] | null;
  onRemove?: () => void;
}) {
  const item = getAt(ctx.options, path);
  return (
    <div className="gm-trait">
      <ItemLine
        ctx={ctx}
        part={part}
        path={path}
        item={isObject(item) ? item : {}}
        rings={rings}
        onRemove={onRemove}
      />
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
function ItemLine({
  ctx,
  part,
  path,
  item,
  rings,
  onRemove,
}: {
  ctx: Ctx;
  part: PartInfo;
  path: Path;
  item: Options;
  rings: number[] | null;
  onRemove?: () => void;
}) {
  const { defs, params, set } = ctx;
  const family = part.family!;
  const member = memberOf(defs, family, item.type);
  const properties = (member?.properties ?? {}) as Record<string, Schema>;
  const without = new Set(['type', ...(part.directions ? ['direction'] : [])]);
  const directions = part.directions
    ? choicesOf(properties.direction)?.filter((d) => part.directions!.includes(String(d.value)))
    : null;
  const direction = String(item.direction ?? properties.direction?.default ?? '');
  return (
    <>
      <Row
        title={typeTitle(family)}
        box={
          <TypePick
            items={typesOf(defs, family, part.types)}
            value={String(item.type ?? '')}
            label={`The type of the ${inSentence(part.title)}`}
            onChange={(type) => set(path, retyped(defs, family, item, type))}
          />
        }
        beside={onRemove && <Close label="Remove it" onClick={onRemove} />}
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
                  {directions.find((d) => String(d.value) === direction)?.title ?? direction}
                </>
              }
              title={directions.find((d) => String(d.value) === direction)?.title ?? direction}
              entries={directions.map((d) => ({
                label: d.title,
                current: String(d.value) === direction,
                onClick: () => set(path, { ...item, direction: d.value }),
              }))}
            />
          }
        />
      )}
      {ctx.rows && (
        <OptionRows
          ctx={ctx.rows}
          node={{ properties }}
          keys={optionsOf(defs, member, without)}
          path={path}
          value={item}
          onChange={(next) => set(path, next, { moved: inPlace })}
        />
      )}
      <ParamRows ctx={ctx} owned={ownedBy(params, path)} rings={rings} />
    </>
  );
}

// The options of a height, as its rows show them under those of its
// trait: its name, as its profile, titled as the height's (else two rows
// of the block are 'Name')
function heightProperties(member: Schema | undefined): Record<string, Schema> {
  const properties = (member?.properties ?? {}) as Record<string, Schema>;
  return 'name' in properties
    ? { ...properties, name: { ...properties.name, title: 'Height name' } }
    : properties;
}

// The height trait paired with a trait (or the one they share): its type,
// or none if it can be, and its parameters a row each under it
function HeightLine({
  ctx,
  part,
  path,
  count,
  rings,
  all,
}: {
  ctx: Ctx;
  part: PartInfo;
  path: Path;
  count: number;
  rings: number[] | null;
  all?: boolean;
}) {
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
      const items: unknown[] = Array.isArray(current)
        ? [...current]
        : current === undefined
          ? []
          : [current];
      while (items.length < Math.max(count, index + 1)) items.push(null);
      items[index] = next;
      const trimmed = items.every((h) => h === null)
        ? undefined
        : items.length === 1
          ? items[0]
          : items;
      return { ...s, options: setAt(s.options, list, trimmed) };
    });
  const member = memberOf(defs, family, item?.type);
  return (
    <>
      <Row
        title={all ? 'Height of all' : 'Height'}
        titleProps={{ title: part.title }}
        box={
          <TypePick
            items={typesOf(defs, family, part.types)}
            value={String(item?.type ?? '')}
            none={part.nullable ? 'Constant' : undefined}
            label={part.title}
            onChange={(type) => set(type === '' ? null : retyped(defs, family, item, type))}
          />
        }
      />
      {item && ctx.rows && (
        <OptionRows
          ctx={ctx.rows}
          node={{ properties: heightProperties(member) }}
          keys={optionsOf(defs, member, new Set(['type']))}
          path={path}
          value={item}
          onChange={set}
        />
      )}
      {item && (
        <ParamRows
          ctx={ctx}
          owned={ownedBy(params, path)}
          rings={rings}
          limit={typeof item.zmax === 'number' ? item.zmax : undefined}
        />
      )}
    </>
  );
}

// Options of their own (e.g. the clouds of a disk), as a form
function ObjectItem({
  ctx,
  part,
  path,
  onRemove,
}: {
  ctx: Ctx;
  part: PartInfo;
  path: Path;
  onRemove?: () => void;
}) {
  const { defs, options, set, project } = ctx;
  const value = getAt(options, path);
  if (!defs || !part.def || !defs[part.def]) return null;
  return (
    <div className="gm-form gm-object">
      <SchemaForm
        defs={defs}
        def={part.def}
        project={project}
        value={isObject(value) ? value : {}}
        onChange={(next) => set(path, next)}
      />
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

// A part of the mass: a piece as a component is (its name, its type and
// what it is made of or follows, its numbers in the tooltip); unfolded, a
// row each of what it follows, of its parts of a type (e.g. the profile of
// a halo) and of its parameters, and its other options, an item that folds
function MassPiece({
  ctx,
  index,
  item,
  colour,
  components,
  open,
  onFold,
  onRekey,
}: {
  ctx: Ctx;
  index: number;
  item: Options;
  // Its colour (a token: of the component it follows, if it does)
  colour: string;
  components: Options[];
  open: boolean;
  onFold: (line: HTMLElement) => void;
  onRekey: (from: string, to: string | null) => void;
}) {
  const { defs, options, params, set } = ctx;
  const path: Path = ['mass', index];
  const refs = referencesOf(defs, 'mass_component', item.type);
  const follows = Object.entries(refs)
    .filter(([, what]) => what === 'components')
    .map(([key]) => key);
  const followed = follows.map((key) => item[key]).find((name) => typeof name === 'string');
  // (its options, each where it goes: the components it follows; its parts
  // of a type, e.g. the profile of a halo, a row each as a single setting
  // of a component; the others with its options)
  const member = memberOf(defs, 'mass_component', item.type);
  const properties = propertiesOf(member);
  const keys = Object.keys(properties).filter(
    (key) => !HEAD_OPTIONS.has(key) && !follows.includes(key),
  );
  const familyOf = (key: string) => familyOfOption(defs, 'mass_component', item.type, key);
  const typed = keys.filter((key) => {
    const family = familyOf(key);
    return family !== null && typesOf(defs, family).length > 0;
  });
  const others = keys.filter((key) => !typed.includes(key));
  // (its own parameters: not those of its parts of a type, under them)
  const owned = ownedBy(params, path).filter(
    (p) => !typed.some((key) => startsWith(p.owner, [...path, key])),
  );
  const partOf = (key: string): PartInfo => ({
    option: key,
    title: typeof properties[key].title === 'string' ? properties[key].title : key,
    description:
      typeof properties[key].description === 'string' ? properties[key].description : undefined,
    family: familyOf(key),
    def: null,
    many: false,
    optional: !requiredOf(member).includes(key),
    nullable: false,
    types: null,
    directions: null,
    heights: null,
  });
  const name = String(item.name ?? '');
  const key = massKey(name);
  // (in a few words: its type, those of what it is made of, e.g. the
  // profile of a halo, and what it follows)
  const inner = Object.entries(item).flatMap(([option, value]) =>
    option !== 'type' && isObject(value) && typeof value.type === 'string'
      ? [typeWords(defs, familyOf(option) ?? '', value.type)]
      : [],
  );
  const words = [
    typeWords(defs, 'mass_component', item.type),
    ...inner,
    ...(followed ? [`follows ${String(followed)}`] : []),
  ].join(', ');
  // (the components it can follow; the one it follows, if not of them)
  const choices = followable(components, item.type).map((c) =>
    componentName(c, components.indexOf(c)),
  );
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
        return {
          ...s,
          options:
            typeof old === 'string' ? withReferencesRenamed(defs, named, 'mass', old, to) : named,
        };
      },
      { moved: inPlace },
    );
  };
  const remove = () => {
    set(path, undefined, { moved: removedFrom(['mass'], index) });
    onRekey(key, null);
  };
  return (
    <div
      className="sh-piece"
      data-open={open || undefined}
      style={{ ['--piece' as string]: `var(--${colour})` }}
    >
      <ProblemField path={path} label={name}>
        <PieceHead
          kind="part of the mass"
          name={name}
          type={words}
          about={ownedBy(params, path)
            .map((p) => paramText(ctx, p))
            .join(' · ')}
          open={open}
          onFold={onFold}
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
              box={
                choices.length > 0 || typeof item[option] === 'string' ? (
                  <TypePick
                    items={[
                      ...(typeof item[option] === 'string' && !choices.includes(item[option])
                        ? [item[option]]
                        : []),
                      ...choices,
                    ].map((choice) => ({ value: choice, label: choice }))}
                    value={String(item[option] ?? '')}
                    label="The component it follows"
                    onChange={(choice) => set([...path, option], choice)}
                  />
                ) : (
                  <span className="gm-words">No component of its kind</span>
                )
              }
            />
          ))}
          {typed.map((option) => (
            <SingleLine
              key={option}
              ctx={ctx}
              part={partOf(option)}
              path={[...path, option]}
              rings={null}
            />
          ))}
          <ParamRows ctx={ctx} owned={owned} rings={null} />
          <MassScales scales={ctx.masses.filter((scale) => scale.component === name)} />
          {others.length > 0 && (
            <Group
              title="More options"
              keys={others.join(' · ')}
              fold={foldOf('options')}
              summary={optionsText(ctx, item, others, 'mass_component')}
            >
              <OtherOptions
                ctx={ctx}
                owner={item}
                family="mass_component"
                base={path}
                keys={others}
              />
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
// row: its title, a menu of the types, each with what it is; none, if it
// can be
function TypePick({
  items,
  value,
  onChange,
  label,
  none,
}: {
  items: TypeChoice[];
  value: string;
  onChange: (type: string) => void;
  label: string;
  none?: string;
}) {
  const current = items.find((t) => t.value === value);
  const pick = (type: string) => type !== value && onChange(type);
  return (
    <ChoiceBox
      label={label}
      text={current?.label ?? (value === '' ? (none ?? 'Choose…') : value)}
      faint={current === undefined && value === ''}
      entries={[
        ...(none ? [{ label: none, current: value === '', onClick: () => pick('') }] : []),
        ...items.map((t) => ({
          label: t.label,
          description: t.description,
          current: t.value === value,
          onClick: () => pick(t.value),
        })),
      ]}
    />
  );
}

type RingsForm = 'sep' | 'len' | 'list';

// How the radii of rings are given, by the form of their option
const RINGS_FORMS: { value: RingsForm; label: string }[] = [
  { value: 'sep', label: 'Evenly, every so far' },
  { value: 'len', label: 'Evenly, so many' },
  { value: 'list', label: 'At the radii given' },
];

// The radii of the rings (or shells): {max, sep}, {max, len} or a list of
// them; a row of how they are given (a change of form keeps the reach of
// the rings and about their number), and of their largest radius and their
// separation or number, or the list of them; what removes them, if they
// can be; and where they are, marks along a line
function RingsRows({
  unit,
  value,
  onChange,
  onRemove,
}: {
  unit: string;
  value: unknown;
  onChange: (value: unknown) => void;
  onRemove?: () => void;
}) {
  const form: RingsForm = Array.isArray(value)
    ? 'list'
    : isObject(value) && 'len' in value
      ? 'len'
      : 'sep';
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
  return (
    <div className="gm-rings">
      <Row
        title="Radii"
        box={
          <ChoiceBox
            label={`How the ${unit} are given`}
            text={RINGS_FORMS.find((each) => each.value === form)!.label}
            entries={RINGS_FORMS.map((each) => ({
              label: each.label,
              current: each.value === form,
              onClick: () => each.value !== form && toForm(each.value),
            }))}
          />
        }
        beside={onRemove && <Close label={`Remove the ${unit}`} onClick={onRemove} />}
      />
      {form === 'list' ? (
        <Row title="List" unit="″" box={<RadiiText radii={radii} onCommit={onChange} />} />
      ) : (
        <>
          <Row
            title="Largest radius"
            unit="″"
            box={
              <NumberInput
                value={numberOr(options.max)}
                label="The largest radius"
                valid={positive}
                settled
                onChange={(m) => onChange({ ...options, max: m })}
              />
            }
          />
          {form === 'sep' ? (
            <Row
              title="Separation"
              unit="″"
              box={
                <NumberInput
                  value={numberOr(options.sep)}
                  label="The separation"
                  valid={positive}
                  settled
                  onChange={(sep) => onChange({ ...options, sep })}
                />
              }
            />
          ) : (
            <Row
              title="Number"
              box={
                <NumberInput
                  value={numberOr(options.len)}
                  label="The number"
                  valid={(n) => Number.isInteger(n) && n >= 2}
                  settled
                  onChange={(len) => onChange({ ...options, len })}
                />
              }
            />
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
      className="sh-num sh-text gm-radii"
      value={text ?? radii.join(', ')}
      rows={2}
      onChange={(event) => setText(event.currentTarget.value)}
      onBlur={() => {
        const numbers = (text ?? '')
          .split(/[\s,]+/)
          .filter(Boolean)
          .map(Number);
        if (
          text !== null &&
          numbers.length >= 2 &&
          numbers.every(Number.isFinite) &&
          numbers.join() !== radii.join()
        )
          onCommit(numbers);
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

// An option of text of a component (e.g. the unit of its light) as a row
// (emptied: left out)
function TextLine({
  ctx,
  owner,
  base,
  option,
  placeholder,
}: {
  ctx: Ctx;
  owner: Options;
  base: Path;
  option: string;
  placeholder: string;
}) {
  const node = propertiesOfType(ctx.defs, owner.type)[option];
  const title = optionTitle(node, option);
  return (
    <Row
      title={title}
      titleProps={{ title: optionAbout(node, option) }}
      box={
        <TextBox
          value={typeof owner[option] === 'string' ? owner[option] : ''}
          placeholder={placeholder}
          label={title}
          onChange={(text) => ctx.set([...base, option], text || undefined, { moved: inPlace })}
        />
      }
    />
  );
}

// The self-absorption of a component of lines (see the library's
// LineOpacity): on or off, and on, the coefficients of its lines, density
// traits as its density traits are (of the types it takes), a list of one
// line without a name or one of each named line
function SelfAbsorption({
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
  const on = isObject(component[part.option]);
  const names = lineList(component.lines).map(lineName);
  const density = parts.find((p) => p.option === 'rptraits');
  const coefficients = (option: string, title: string): PartInfo => ({
    option,
    title,
    description:
      'The coefficient 1/S of the line (S its source function): density polar traits, which add up',
    family: 'rpt',
    def: null,
    many: true,
    optional: false,
    nullable: false,
    types: density?.types ?? null,
    directions: null,
    heights: null,
  });
  // (the lists of traits, each with where it is)
  const lists =
    names.length === 0
      ? [{ base: path, list: coefficients('coefficients', 'Coefficients') }]
      : names.map((name) => ({
          base: [...path, 'coefficients'],
          list: coefficients(name, `Coefficients of ${name}`),
        }));
  return (
    <>
      <ProblemField path={path} label={part.title}>
        <Row
          title={part.title}
          titleProps={{ title: about(part.description, part.option) }}
          box={
            <OnOff
              label={part.title}
              description={part.description}
              on={on}
              onChange={(next) => ctx.set(path, next ? startOfPart(ctx.defs, part) : undefined)}
            />
          }
        />
      </ProblemField>
      {on &&
        lists.map(({ base: at, list }) => (
          <TraitGroup
            key={list.option}
            ctx={ctx}
            part={list}
            base={at}
            rings={rings}
            fold={foldOf(`${part.option}.${list.option}`)}
          />
        ))}
    </>
  );
}

// The lines or the bands of a component, in their row: the names of those
// it has, each with what removes it, and what adds one
function NameChips({
  names,
  none,
  titleOf,
  what,
  onRemove,
  children,
}: {
  names: string[];
  none: string;
  titleOf: (i: number) => string;
  what: string;
  onRemove: (i: number) => void;
  children: ReactNode;
}) {
  return (
    <div className="gm-chips">
      {names.length === 0 && <span className="gm-none">{none}</span>}
      {names.map((name, i) => (
        <Chip
          key={name}
          title={titleOf(i)}
          onRemove={() => onRemove(i)}
          removeLabel={`Remove the ${what} ${name}`}
        >
          {name}
        </Chip>
      ))}
      {children}
    </div>
  );
}

// A list of lines or bands as its option holds it (none: left out; one:
// alone)
const asGiven = (list: unknown[]) =>
  list.length === 0 ? undefined : list.length === 1 ? list[0] : list;

// The bands of a component of a continuum: every band by default; else
// those named, of the images of the project, or by a name typed (one of the
// section bands of a setup)
function BandsLine({
  project,
  bands: value,
  onChange,
}: {
  project: string;
  bands: unknown;
  onChange: (bands: unknown) => void;
}) {
  const [naming, setNaming] = useState(false);
  const bands = lineList(value);
  const named = bands.map(lineName);
  const known = useProjectBands(project).filter((band) => !named.includes(band.name));
  const add = (band: unknown) => onChange(asGiven([...bands, band]));
  const title = 'Name a band: one of the images of the project, or of a setup';
  return (
    <NameChips
      names={named}
      none="Every band"
      what="band"
      titleOf={(i) => (i === 0 ? 'Its flux from the density' : 'A ratio of flux to the first')}
      onRemove={(i) => onChange(asGiven(bands.toSpliced(i, 1)))}
    >
      {naming ? (
        <NameText
          value=""
          onCommit={(name) => {
            setNaming(false);
            if (!named.includes(name)) add(known.find((band) => band.name === name) ?? name);
          }}
          onCancel={() => setNaming(false)}
        />
      ) : known.length === 0 ? (
        <AddButton title={title} onClick={() => setNaming(true)} />
      ) : (
        <DropMenu
          label="Add a band"
          width={260}
          returnFocus={false}
          entries={[
            ...known.map((band) => ({
              label: band.name,
              description: band.wavelength,
              onClick: () => add(band),
            })),
            { line: true as const },
            { label: 'Another…', onClick: () => setNaming(true) },
          ]}
          target={<AddButton title={title} />}
        />
      )}
    </NameChips>
  );
}

// The lines of a component of lines: by default one line at the velocity
// of the spectral axis, whatever it is; else lines of the catalogue (or of
// the configuration, kept as they are), the first the one whose flux the
// density gives, the others of a ratio of flux to it
function LinesLine({
  lines: value,
  onChange,
}: {
  lines: unknown;
  onChange: (lines: unknown) => void;
}) {
  const catalogue = (useLines().data ?? []) as { name: string; rest: string }[];
  const lines = lineList(value);
  const named = lines.map(lineName);
  const restOfLine = (name: string) =>
    catalogue.find((line) => line.name === name)?.rest ?? 'A line of the configuration';
  return (
    <NameChips
      names={named}
      none="Any line"
      what="line"
      titleOf={(i) =>
        `${restOfLine(named[i])}${i === 0 ? ' · its flux from the density' : ' · a ratio of flux to the first'}`
      }
      onRemove={(i) => onChange(asGiven(lines.toSpliced(i, 1)))}
    >
      <DropMenu
        label="Add a line"
        width={260}
        entries={catalogue
          .filter((line) => !named.includes(line.name))
          .map((line) => ({
            label: line.name,
            description: line.rest,
            onClick: () => onChange(asGiven([...lines, line.name])),
          }))}
        target={
          <AddButton title="Name a line of the catalogue (without one: the line of the data)" />
        }
      />
    </NameChips>
  );
}

// Whether an option is a plain text (or none): of no format (e.g. not a
// unit, a file or an expression), which a box holds
function isText(node: Schema): boolean {
  const branches = ((node.anyOf as Schema[] | undefined) ?? [node]).filter(
    (b) => b.type !== 'null',
  );
  return (
    branches.length > 0 &&
    branches.every((b) => b.type === 'string' && b.format === undefined && b.enum === undefined)
  );
}

function numberOr(value: unknown): number | undefined {
  return typeof value === 'number' ? value : undefined;
}

function omitKeys(options: Options, keys: Set<string>): Options {
  return Object.fromEntries(Object.entries(options).filter(([key]) => !keys.has(key)));
}

// The radii of the rings (or shells) of a component in a few words: how
// many, and how far they reach (in kpc too, if its distance is known)
function ringsText(ctx: Ctx, value: unknown): string {
  const radii = ringRadii(value);
  if (radii.length === 0) return 'none';
  const [first, last] = [radii[0], radii[radii.length - 1]].map((radius) => significant(radius, 4));
  const reach =
    ctx.kpcPerArcsec === null
      ? ''
      : ` (${lengthText(radii[radii.length - 1] * ctx.kpcPerArcsec, 3)})`;
  return `${radii.length}, from ${first} to ${last}″${reach}`;
}
