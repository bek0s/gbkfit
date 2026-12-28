// The picture of a galaxy: as many views as wanted, arranged freely (see
// Dockview: each a panel that can be dragged beside, under or into
// another, resized and maximised), or by a preset of 1, 2 or 4; the
// arrangement is kept for the next time. Each view picks what it shows
// from a menu: the galaxy through an observation of the project (as it
// records it), the galaxy itself (as seen, face-on or edge-on: its light,
// velocity or dispersion; its profiles along the radius; its mass; its
// light in 3d, as slices or a volume to turn), and the extra outputs of
// the library's evaluation (see the library's Extras), each with its title
// and what it is, as the server lists them. The arrangement is a preference
// of the user (see preferences: the same in every browser).
import { useIsFetching } from '@tanstack/react-query';
import { DockviewReact, type DockviewApi, type DockviewReadyEvent, type IDockviewPanelHeaderProps, type IDockviewPanelProps } from 'dockview-react';
import 'dockview-react/dist/styles/dockview.css';
import { createContext, useContext, useMemo, useRef, type ReactNode } from 'react';
import { useComponentTypes, useGalaxyCube, useGalaxyCurves, useGalaxyExtra, useGalaxyVolume, usePV, type GalaxyExtraInfo, type GalaxyRender } from '../../api/queries';
import { MapPanel, SelectTools, useMapLook } from '../../components/MapPanel';
import { Choice } from '../../components/ui/inputs';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { CurvePlot, massCurves } from '../../components/CurvePlot';
import { coloursOf, type Part } from './colours';
import { componentsOf } from './options';
import type { Options } from '../../components/schema';
import { frameAbout, type SkyFrame } from '../../components/sky';
import { unitText } from '../../components/units';
import { preference, setPreference } from '../../api/preferences';
import { PVPlot } from './PV';
import { Profiles, PROFILE_QUANTITIES, type ProfileQuantity } from './Profiles';
import { SeenView } from './Seen';
import { hasHeight, RenderMap, type Orientation, type Quantity } from './Viewer';
import type { ComponentTypes } from './types';
import { Slices, VolumeView } from './Volume';

// What a view shows
export type ViewKind =
  | { kind: 'seen' }
  | { kind: 'map'; orientation: Orientation; quantity: Quantity }
  | { kind: 'profiles'; quantity: ProfileQuantity }
  | { kind: 'mass' }
  | { kind: 'slices' }
  | { kind: '3d' }
  | { kind: 'pv'; axis: 'major' | 'minor' }
  | { kind: 'extra'; name: string; ids: Record<string, string>; title: string };

// What the views share: the galaxy as it settles (the last that the
// library could make, while it has a problem), what sees it, its
// components and their colours
interface ViewsData {
  project: string;
  galaxy: Options | undefined;
  properties: Record<string, unknown>;
  // Why there is no galaxy to draw, or (of problems) an earlier one
  why: 'empty' | 'problems' | 'waiting';
  components: Part[];
  // The parts of the mass and their colours
  mass: Part[];
  isolated: string | null;
  observations: string[];
  seenBy: string | null;
  kpcPerArcsec: number | null;
  rings: number[] | null;
  // Whether a component dims the light of the others
  dusty: boolean;
  // Whether it is all in a plane: a line, seen edge-on
  flat: boolean;
  // The render of the galaxy as seen, small: its curves, and the list of
  // the extra outputs of its evaluation; and why there is none
  render: GalaxyRender | undefined;
  error: Error | null;
}

const ViewsContext = createContext<ViewsData | null>(null);

function useViews(): ViewsData {
  const data = useContext(ViewsContext);
  if (data === null) throw new Error('a view is used out of Views');
  return data;
}

// What the bar says of the views while the galaxy has a problem
const LAST_PICTURE = 'The last picture: the galaxy has an error (see the head)';

const LAYOUT_KEY = 'galaxy-views';
const isLayout = (value: unknown): value is object => typeof value === 'object' && value !== null;

// What a view through an observation shows while none is chosen: the
// galaxy itself, on the sky
function shownKind(kind: ViewKind, seenBy: string | null): ViewKind {
  return kind.kind === 'seen' && seenBy === null ? { kind: 'map', orientation: 'sky', quantity: 'velocity' } : kind;
}

// The views of a preset of a number of them: the galaxy as observed, its
// profiles, edge-on (not of a flat one, a line), slices of its light in 3d
function presetKinds(flat: boolean): ViewKind[] {
  return [
    { kind: 'seen' },
    { kind: 'profiles', quantity: 'speed' },
    ...(flat ? [] : [{ kind: 'map', orientation: 'edge-on', quantity: 'light' } as const]),
    { kind: 'slices' },
  ];
}

let panelCount = 0;
function panelId(): string {
  panelCount += 1;
  return `view-${Date.now().toString(36)}-${panelCount}`;
}

// The views as a preset: 1, 2 side by side, or 4 in a square (3, of a
// flat galaxy)
function applyPreset(api: DockviewApi, count: 1 | 2 | 4, flat: boolean) {
  const kinds = presetKinds(flat);
  api.clear();
  const add = (kind: ViewKind, position?: { referencePanel: string; direction: 'right' | 'below' }) => {
    const id = panelId();
    api.addPanel({ id, component: 'view', params: { view: kind }, title: titleOf(kind).title, ...(position ? { position } : {}) });
    return id;
  };
  const first = add(kinds[0]);
  if (count === 1) return;
  const second = add(kinds[1], { referencePanel: first, direction: 'right' });
  if (count === 2) return;
  add(kinds[2], { referencePanel: first, direction: 'below' });
  if (kinds.length > 3) add(kinds[3], { referencePanel: second, direction: 'below' });
}

export interface ViewsProps extends Omit<ViewsData, 'dusty' | 'flat' | 'render' | 'error'> {
  onSeenBy: (observation: string | null) => void;
}

export function Views(props: ViewsProps) {
  const { project, galaxy, properties, seenBy, observations, onSeenBy } = props;
  const seen = seenBy !== null && observations.includes(seenBy) ? seenBy : null;
  const { data: render, error } = useGalaxyCurves(project, galaxy, properties);
  const types = useComponentTypes().data as ComponentTypes | undefined;
  const dusty = componentsOf(galaxy ?? {}).some((c) => types?.[String(c.type)]?.role === 'dust');
  const flat = galaxy !== undefined && !hasHeight(galaxy);
  const data: ViewsData = { ...props, seenBy: seen, dusty, flat, render, error };
  const api = useRef<DockviewApi | null>(null);
  const fetching = useIsFetching({ queryKey: ['view'] });
  // (the galaxy is shown through the observation chosen: by the views that
  // are, or else by the first of it on the sky)
  const pick = (observation: string | null) => {
    const panels = (api.current?.panels ?? []).map((panel) => ({ panel, view: panel.params?.view as ViewKind }));
    if (observation !== null && !panels.some(({ view }) => view.kind === 'seen')) {
      const sky = panels.find(({ view }) => view.kind === 'map' && view.orientation === 'sky')?.panel;
      sky?.api.updateParameters({ view: { kind: 'seen' } });
    }
    onSeenBy(observation);
  };
  const onReady = (event: DockviewReadyEvent) => {
    api.current = event.api;
    const saved = preference<object | null>(LAYOUT_KEY, isLayout, null);
    try {
      if (saved) event.api.fromJSON(saved as Parameters<DockviewApi['fromJSON']>[0]);
      else applyPreset(event.api, 4, flat);
    } catch {
      applyPreset(event.api, 4, flat);
    }
    if (event.api.panels.length === 0) applyPreset(event.api, 4, flat);
    // (kept as it settles: a drag changes it many times)
    let timer: ReturnType<typeof setTimeout> | undefined;
    event.api.onDidLayoutChange(() => {
      clearTimeout(timer);
      timer = setTimeout(() => setPreference(LAYOUT_KEY, event.api.toJSON()), 500);
    });
  };
  return (
    <ViewsContext.Provider value={data}>
      <div className="gv">
        <div className="gv-tool">
          <span className="gv-lab">Views</span>
          <div className="gv-mini" role="group" aria-label="A preset of views">
            {([1, 2, 4] as const).map((n) => (
              <button key={n} onClick={() => api.current && applyPreset(api.current, n, flat)} title={`${n} ${n === 1 ? 'view' : 'views'}`}>
                {n}
              </button>
            ))}
          </div>
          <button
            className="gv-add"
            onClick={() => {
              const dock = api.current;
              if (!dock) return;
              const kind: ViewKind = { kind: 'map', orientation: 'face-on', quantity: 'light' };
              const last = dock.panels.at(-1);
              dock.addPanel({ id: panelId(), component: 'view', params: { view: kind }, title: titleOf(kind).title, ...(last ? { position: { referencePanel: last.id, direction: 'right' as const } } : {}) });
            }}
            title="Add a view (drag its head to place it)"
          >
            + view
          </button>
          <span className="gv-lab">observed by</span>
          <div className="gv-seen">
            <Choice
              items={[{ value: '', label: 'no observation' }, ...observations.map((name) => ({ value: name, label: name }))]}
              value={seen ?? ''}
              onChange={(next) => pick(next === '' ? null : next)}
              label="The observation that the views of what it sees take"
            />
          </div>
          {galaxy !== undefined && props.why === 'problems' ? (
            <span className="gv-status" data-bad title={LAST_PICTURE}>
              {LAST_PICTURE}
            </span>
          ) : (
            // (said only while it renders)
            <span className="gv-status">{fetching > 0 ? 'rendering…' : ''}</span>
          )}
        </div>
        {galaxy === undefined ? (
          <div className="gv-empty">{props.why === 'waiting' ? <div className="gx-map-wait" /> : <EmptyNote why={props.why} />}</div>
        ) : (
          // (the dock takes the size of its own element, padding and all: the
          // margin around it is its frame's)
          <div className="gv-dock-frame">
            <DockviewReact
              className="gv-dock"
              theme={{ name: 'studio', className: 'dockview-theme-studio', gap: 8 }}
              components={{ view: ViewBody }}
              defaultTabComponent={ViewHead}
              singleTabMode="fullwidth"
              onReady={onReady}
            />
          </div>
        )}
      </div>
    </ViewsContext.Provider>
  );
}

function EmptyNote({ why }: { why: 'empty' | 'problems' }) {
  return (
    <div className="gx-empty">
      <p>{why === 'empty' ? 'An empty galaxy.' : 'Nothing to show.'}</p>
      <p className="note">{why === 'empty' ? 'It has no components and no mass.' : 'The library cannot make the galaxy: its problems are in the model.'}</p>
    </div>
  );
}

// Why a flat galaxy is not drawn edge-on
const FLAT = 'Its disks are thin: edge-on, a line';

// The title of a view, and what it is under it: what sees it, of a view
// through an observation, and that its light in 3d is that before its
// dust dims it, if it has any (the others show the galaxy itself, and
// their switches say what of it)
function titleOf(kind: ViewKind, seenBy: string | null = null, dusty = false): { title: string; small: string } {
  const undimmed = dusty ? 'without its dust' : '';
  switch (kind.kind) {
    case 'seen':
      return { title: 'As observed', small: seenBy ? `by ${seenBy}` : '' };
    case 'map':
      return { title: kind.orientation === 'sky' ? 'On the sky' : kind.orientation === 'face-on' ? 'Face-on' : 'Edge-on', small: '' };
    case 'profiles':
      return { title: 'Profiles', small: '' };
    case 'mass':
      return { title: 'Mass model', small: '' };
    case 'slices':
      return { title: 'Slices of the light', small: undimmed };
    case '3d':
      return { title: 'In 3d', small: undimmed };
    case 'pv':
      return { title: 'Position–velocity', small: '' };
    case 'extra':
      return { title: kind.title, small: '' };
  }
}

// The menu of what a view shows: through the observation, the galaxy
// itself, the extra outputs of the library
function viewEntries(current: ViewKind, data: ViewsData, choose: (kind: ViewKind) => void): MenuEntry[] {
  const same = (kind: ViewKind) => JSON.stringify(kind) === JSON.stringify(current);
  const entry = (label: string, description: string, kind: ViewKind, disabled = false): MenuEntry => ({
    label,
    description,
    current: same(kind),
    disabled,
    onClick: () => choose(kind),
  });
  const extras = (data.render?.extras ?? []).filter((x) => x.ndim >= 1 && x.ndim <= 3);
  return [
    { section: data.seenBy ? `Through ${data.seenBy}` : 'Through an observation' },
    entry('As observed', data.seenBy ? 'Its cube or maps, as the observation records them: channels, spectra, moments' : 'Choose what sees the galaxy, in the bar above', { kind: 'seen' }, !data.seenBy),
    { section: 'The galaxy itself' },
    entry('On the sky', 'Light, velocity and dispersion, at the orientation of its parameters', { kind: 'map', orientation: 'sky', quantity: 'light' }),
    entry('Face-on', 'Light, velocity (its motions in its plane) and dispersion', { kind: 'map', orientation: 'face-on', quantity: 'light' }),
    entry('Edge-on', data.flat ? FLAT : 'Light, velocity and dispersion', { kind: 'map', orientation: 'edge-on', quantity: 'light' }, data.flat),
    entry('Profiles', 'Every trait along the radius: speeds, dispersion, density, orientation', { kind: 'profiles', quantity: 'speed' }),
    entry('Mass model', 'The circular speeds of its mass and of each part', { kind: 'mass' }),
    entry('Slices of the light', 'Its light in 3d, at heights above its plane', { kind: 'slices' }),
    entry('In 3d', 'Its light as a volume to turn', { kind: '3d' }),
    entry('Position–velocity', 'Its cube along a slit through its centre, on the major or the minor axis of its main component, with its rotation over it', { kind: 'pv', axis: 'major' }),
    ...(extras.length ? [{ section: 'Extra outputs of the library' } as MenuEntry] : []),
    ...extras.map((x) => entry(extraLabel(x), x.description, { kind: 'extra', name: x.name, ids: x.ids, title: extraLabel(x) })),
  ];
}

// An extra output by its title and what it is of (e.g. its component)
function extraLabel(extra: GalaxyExtraInfo): string {
  const of = extra.ids.component ?? (extra.name.startsWith('total_') ? 'all' : null);
  return of ? `${extra.title} · ${of}` : extra.title;
}

// The head of a view: what it shows (a menu), the switches of its kind
// (e.g. light, velocity, dispersion; when the head is narrow, a menu of
// them) and, as it is pointed at, what maximises and closes it
function ViewHead(props: IDockviewPanelHeaderProps<{ view: ViewKind }>) {
  const data = useViews();
  const kind = shownKind(props.params.view, data.seenBy);
  const choose = (next: ViewKind) => {
    props.api.updateParameters({ view: next });
    props.api.setTitle(titleOf(next).title);
    // (what a view shows is of the arrangement kept, but not a change of
    // its layout: kept here)
    setPreference(LAYOUT_KEY, props.containerApi.toJSON());
  };
  const { title, small } = titleOf(kind, data.seenBy, data.dusty);
  // (the choices of its kind: their labels, which is on, what each makes)
  let choices: { label: string; on: boolean; kind: ViewKind }[] = [];
  if (kind.kind === 'map') {
    choices = (['light', 'velocity', 'dispersion'] as Quantity[]).map((q) => ({ label: q[0].toUpperCase() + q.slice(1), on: kind.quantity === q, kind: { ...kind, quantity: q } }));
  } else if (kind.kind === 'pv') {
    choices = (['major', 'minor'] as const).map((axis) => ({ label: axis === 'major' ? 'Major axis' : 'Minor axis', on: kind.axis === axis, kind: { ...kind, axis } }));
  } else if (kind.kind === 'profiles') {
    choices = PROFILE_QUANTITIES.map((q) => ({ label: q.label, on: kind.quantity === q.value, kind: { ...kind, quantity: q.value } }));
  }
  const switches: ReactNode =
    choices.length > 0 ? (
      <>
        <span className="gv-switches">
          {choices.map((c) => (
            <button key={c.label} data-on={c.on || undefined} onClick={() => choose(c.kind)}>
              {c.label}
            </button>
          ))}
        </span>
        <DropMenu
          label="What of it the view shows"
          width={200}
          at="end"
          entries={choices.map((c) => ({ label: c.label, current: c.on, onClick: () => choose(c.kind) }))}
          target={<button className="gv-switch-menu">{choices.find((c) => c.on)?.label}</button>}
        />
      </>
    ) : null;
  return (
    <div className="gv-head" data-max={props.api.isMaximized() || undefined} onPointerDown={(event) => (event.target as HTMLElement).closest('button') && event.stopPropagation()}>
      <DropMenu
        label="What the view shows"
        width={340}
        entries={viewEntries(kind, data, choose)}
        target={
          <button className="gv-pick">
            {title} {small && <small>{small}</small>}
          </button>
        }
      />
      <span className="gv-tail">{switches}</span>
      <button className="gv-x" title={props.api.isMaximized() ? 'Back to the views' : 'Maximise it'} onClick={() => (props.api.isMaximized() ? props.api.exitMaximized() : props.api.maximize())}>
        ⤢
      </button>
      <button className="gv-x" title="Close it" onClick={() => props.api.close()}>
        ×
      </button>
    </div>
  );
}

// The body of a view: what it shows
function ViewBody(props: IDockviewPanelProps<{ view: ViewKind }>) {
  const data = useViews();
  const kind = shownKind(props.params.view, data.seenBy);
  return <div className="gv-body">{data.galaxy && <ViewContent kind={kind} data={data} galaxy={data.galaxy} />}</div>;
}

function ViewContent({ kind, data, galaxy }: { kind: ViewKind; data: ViewsData; galaxy: Options }) {
  const colours = coloursOf(data.components);
  const massColours = coloursOf(data.mass);
  // (a galaxy without components, of mass alone, emits no light: its
  // curves only)
  if (componentsOf(galaxy).length === 0 && kind.kind !== 'profiles' && kind.kind !== 'mass') {
    return (
      <div className="gv-empty">
        <div className="gx-empty">
          <p>No light.</p>
          <p className="note">No component has a density that emits it.</p>
        </div>
      </div>
    );
  }
  switch (kind.kind) {
    case 'seen':
      return data.seenBy && <SeenView project={data.project} galaxy={galaxy} properties={data.properties} observation={data.seenBy} render={data.render} />;
    case 'map':
      if (kind.orientation === 'edge-on' && data.flat) return <p className="note gv-note">{FLAT}.</p>;
      return <RenderMap project={data.project} galaxy={galaxy} properties={data.properties} orientation={kind.orientation} quantity={kind.quantity} isolated={data.isolated} />;
    case 'profiles':
      if (data.error) return <p className="gx-error gv-note">{data.error.message}</p>;
      return <Profiles render={data.render} quantity={kind.quantity} options={galaxy} colours={colours} massColours={massColours} rings={data.rings} />;
    case 'mass':
      if (data.error) return <p className="gx-error gv-note">{data.error.message}</p>;
      return data.render ? (
        <CurvePlot curves={massCurves(data.render, colours, massColours)} radius={data.render.curves.radius ?? []} rings={data.rings} unit="km/s" empty="No circular speeds: the galaxy has no mass." />
      ) : (
        <div className="gx-map-wait" />
      );
    case 'slices':
      return <SlicesView data={data} galaxy={galaxy} />;
    case '3d':
      return <Volume3DView data={data} galaxy={galaxy} />;
    case 'pv':
      return <PVView data={data} galaxy={galaxy} axis={kind.axis} />;
    case 'extra':
      return <ExtraView data={data} galaxy={galaxy} extra={kind} />;
  }
}

// The position-velocity diagram of the galaxy (see PVPlot): of its cube,
// as seen, along a slit through its centre, on its major axis or its
// minor axis (where the server places it: its first component with a
// position angle, see Placement); on the major axis, with its rotation
// projected on the line of sight over it (see Rotation), as the fit
// board draws it
function PVView({ data, galaxy, axis }: { data: ViewsData; galaxy: Options; axis: 'major' | 'minor' }) {
  const cube = useGalaxyCube(data.project, galaxy, data.properties, 'sky', 128);
  const pa = (cube.data?.placement.posa ?? 0) + (axis === 'minor' ? 90 : 0);
  // (through the middle of the cube, which is about the galaxy)
  const pv = usePV(cube.data?.path, 0, pa, null);
  const error = cube.error ?? pv.error;
  if (error) return <p className="gx-error gv-note">{error.message}</p>;
  if (!pv.data) return <div className="gx-map-wait" />;
  const rotation = axis === 'major' ? cube.data?.rotation : null;
  const model = rotation ? rotation.positions.map((position, i) => ({ position, velocity: rotation.velocities[i] })) : null;
  return <PVPlot pv={pv.data} model={model} />;
}

function SlicesView({ data, galaxy }: { data: ViewsData; galaxy: Options }) {
  const volume = useGalaxyVolume(data.project, galaxy, data.properties, 96);
  return <Slices volume={volume.data} error={volume.error} kpcPerArcsec={data.kpcPerArcsec} />;
}

function Volume3DView({ data, galaxy }: { data: ViewsData; galaxy: Options }) {
  const volume = useGalaxyVolume(data.project, galaxy, data.properties, 96);
  return <VolumeView volume={volume.data} error={volume.error} />;
}

// An extra output of the library: a map (of an image, or of a cube along
// its depth, summed), or a curve
function ExtraView({ data, galaxy, extra }: { data: ViewsData; galaxy: Options; extra: { name: string; ids: Record<string, string> } }) {
  const rendered = useGalaxyExtra(data.project, galaxy, data.properties, extra, 'sky', 128);
  const shown = useMemo(() => {
    const e = rendered.data;
    if (!e) return null;
    if (e.shape.length === 1) return { kind: 'curve' as const, values: Array.from(e.values) };
    const [ny, nx] = e.shape.slice(-2);
    let values = e.values;
    if (e.shape.length === 3) {
      // (a cube with a depth axis: summed along it, as seen)
      const nz = e.shape[0];
      values = new Float32Array(nx * ny);
      for (let z = 0; z < nz; z++) for (let i = 0; i < nx * ny; i++) values[i] += Number.isFinite(e.values[z * nx * ny + i]) ? e.values[z * nx * ny + i] : 0;
    }
    let low = Infinity;
    let high = -Infinity;
    for (const v of values) if (Number.isFinite(v)) [low, high] = [Math.min(low, v), Math.max(high, v)];
    return { kind: 'map' as const, values, nx, ny, range: (low <= high ? [low, high === low ? low + 1 : high] : [0, 1]) as [number, number], unit: unitText(e.unit), frame: frameAbout(e.centre, e.step, [nx, ny]) };
  }, [rendered.data]);
  if (rendered.error) return <p className="gx-error gv-note">{rendered.error.message}</p>;
  if (!shown) return <div className="gx-map-wait" />;
  if (shown.kind === 'curve') {
    return <CurvePlot curves={[{ name: 'extra', label: rendered.data?.title ?? '', colour: 'accent', values: shown.values }]} radius={shown.values.map((_, i) => i)} unit={rendered.data?.unit ?? ''} empty="No values." />;
  }
  return <ExtraMap map={shown} name={extra.name} title={rendered.data?.title ?? extra.name} />;
}

function ExtraMap({ map, name, title }: { map: { values: Float32Array; nx: number; ny: number; range: [number, number]; unit: string; frame: SkyFrame }; name: string; title: string }) {
  const look = useMapLook([map.ny, map.nx], map.frame);
  return (
    <div className="gx-render">
      <MapPanel
        look={look}
        values={map.values}
        range={map.range}
        diverging={map.unit === 'km/s' && name.startsWith('v')}
        unit={map.unit}
        stretchKey={`extra/${name}`}
        pixels={false}
        smooth
        label={title}
        over={() => (
          <div className="gx-over">
            <SelectTools look={look} />
          </div>
        )}
      />
    </div>
  );
}
