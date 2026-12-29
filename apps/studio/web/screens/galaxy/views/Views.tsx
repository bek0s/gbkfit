// The picture of a galaxy: as many views as wanted, arranged freely (see
// Dockview: each a pane that can be dragged beside, under or into another,
// resized and maximised), or by a preset of 1, 2 or 4 (in a narrow picture
// one under the other); the arrangement is kept for the next time (that of
// a narrow picture apart). Each view picks what it shows from a menu: the
// galaxy through an observation of the project (as it records it), the
// galaxy itself (as seen, face-on or edge-on: its light, velocity or
// dispersion; its profiles along the radius; its mass; its light in 3d, as
// slices or a volume to turn), and the extra outputs of the library's
// evaluation (see the library's Extras), each with its title and what it
// is, as the server lists them. Over them, one row of tools for all: the
// preset, what adds a view, how wide a field the maps show, the scale of
// the light, and what sees the galaxy. The arrangement is a preference of
// the user (see preferences: the same in every browser).
import { useElementSize } from '@mantine/hooks';
import { useIsFetching } from '@tanstack/react-query';
import {
  DockviewReact,
  type DockviewApi,
  type DockviewReadyEvent,
  type IDockviewPanelHeaderProps,
  type IDockviewPanelProps,
} from 'dockview-react';
import 'dockview-react/dist/styles/dockview.css';
import { createContext, useContext, useMemo, useRef, useState } from 'react';
import { coloursOf, type Part } from '@/entities/galaxy/colours';
import { componentsOf } from '@/entities/galaxy/components';
import { massCurves } from '@/entities/galaxy/curves';
import type { ComponentTypes } from '@/entities/galaxy/parts';
import type { Options } from '@/entities/library/schema';
import { preference, setPreference } from '@/shared/api/preferences';
import type { ExtraOutputInfo } from '@/shared/api/contract';
import {
  useComponentTypes,
  useGalaxyCube,
  useGalaxyCurves,
  useGalaxyExtra,
  useGalaxyVolume,
  usePV,
  type GalaxyRender,
} from '@/shared/api/queries';
import { frameAbout, type SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import type { Scale } from '@/shared/map/ColourBar';
import { MapField, MapPanel, SelectTools, useMapLook } from '@/shared/map/MapPanel';
import { useZoom, type KeptZoom } from '@/shared/map/MapView';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import { Caret } from '@/shared/ui/button/buttons';
import { ChoiceBox } from '@/shared/ui/field/fields';
import { Segments } from '@/shared/ui/field/inputs';
import { ClearIcon } from '@/shared/ui/icons/icons';
import { DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';
import { AddButton } from '@/shared/ui/sheet/pieces';
import {
  BeforeError,
  Picture,
  TextTool,
  ToolBar,
  ToolButton,
  ToolMenu,
} from '@/shared/ui/view/views';
import { LIGHT_SCALES } from './light';
import { PaneScope, PaneTools, PaneToolsPlace, PaneToolsProvider } from './paneTools';
import { Profiles, PROFILE_QUANTITIES, type ProfileQuantity } from './Profiles';
import { PVPlot } from './PV';
import { SeenView } from './Seen';
import { hasHeight, RenderMap, type Orientation, type Quantity } from './Viewer';
import { ViewError } from './ViewError';
import { Slices, VolumeView } from './Volume';

// What a view shows
type ViewKind =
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
  // The scale of its light
  scale: Scale;
  // The part of the maps of an orientation shown
  zoomOf: (orientation: Orientation) => KeptZoom;
  // Where the arrangement is kept
  layoutKey: string;
}

const ViewsContext = createContext<ViewsData | null>(null);

function useViews(): ViewsData {
  const data = useContext(ViewsContext);
  if (data === null) throw new Error('a view is used out of Views');
  return data;
}

// Where the arrangement of the views is kept, and that of a picture
// narrower than NARROW (px)
const LAYOUT_KEY = 'galaxy-views';
const NARROW_LAYOUT_KEY = 'galaxy-views-narrow';
const NARROW = 560;
const isLayout = (value: unknown): value is object => typeof value === 'object' && value !== null;

// The least height of a view in a narrow picture, which scrolls (px)
const LEAST_HEIGHT = 300;

// What the maps of the galaxy show, one field for all of them: its width,
// of the width of the whole, and its middle in those of each orientation
// (as fractions of the map; none: the middle of the map)
interface Field {
  side: number;
  middles: Partial<Record<Orientation, [number, number]>>;
}

// The pixels across the map that the tools of the field step on (as those
// of a render, see Viewer)
const PIXELS = 384;

// What a view through an observation shows while none is chosen: the
// galaxy itself, on the sky
function shownKind(kind: ViewKind, seenBy: string | null): ViewKind {
  return kind.kind === 'seen' && seenBy === null
    ? { kind: 'map', orientation: 'sky', quantity: 'velocity' }
    : kind;
}

// The views of a preset, the first of them: the galaxy as observed, its
// profiles, edge-on (of a flat one, which is a line edge-on, its positions
// and velocities along its major axis), slices of its light
function presetKinds(flat: boolean): ViewKind[] {
  return [
    { kind: 'seen' },
    { kind: 'profiles', quantity: 'speed' },
    flat
      ? { kind: 'pv', axis: 'major' }
      : { kind: 'map', orientation: 'edge-on', quantity: 'light' },
    { kind: 'slices' },
  ];
}

let panelCount = 0;
function panelId(): string {
  panelCount += 1;
  return `view-${Date.now().toString(36)}-${panelCount}`;
}

const PRESETS = ['1', '2', '4'] as const;
type Preset = (typeof PRESETS)[number];

// The views as a preset: 1, 2 side by side, or 4 in a square; in a narrow
// picture, one under the other
function applyPreset(api: DockviewApi, preset: Preset, flat: boolean, narrow: boolean) {
  const count = Number(preset);
  const kinds = presetKinds(flat).slice(0, count);
  api.clear();
  const add = (
    kind: ViewKind,
    position?: { referencePanel: string; direction: 'right' | 'below' },
  ) => {
    const id = panelId();
    api.addPanel({
      id,
      component: 'view',
      params: { view: kind },
      title: titleOf(kind).title,
      ...(position ? { position } : {}),
    });
    return id;
  };
  if (narrow) {
    kinds.reduce<string | undefined>(
      (above, kind) =>
        add(kind, above === undefined ? undefined : { referencePanel: above, direction: 'below' }),
      undefined,
    );
    return;
  }
  const first = add(kinds[0]);
  if (count === 1) return;
  const second = add(kinds[1], { referencePanel: first, direction: 'right' });
  if (count === 2) return;
  add(kinds[2], { referencePanel: first, direction: 'below' });
  add(kinds[3], { referencePanel: second, direction: 'below' });
}

interface ViewsProps extends Omit<
  ViewsData,
  'dusty' | 'flat' | 'render' | 'error' | 'scale' | 'zoomOf' | 'layoutKey'
> {
  onSeenBy: (observation: string | null) => void;
  // (all the components again, not one alone)
  onShowAll: () => void;
}

export function Views(props: ViewsProps) {
  const { project, galaxy, properties, seenBy, observations, isolated, why, onSeenBy, onShowAll } =
    props;
  const seen = seenBy !== null && observations.includes(seenBy) ? seenBy : null;
  const { data: render, error } = useGalaxyCurves(project, galaxy, properties);
  const types = useComponentTypes().data as ComponentTypes | undefined;
  const dusty = componentsOf(galaxy ?? {}).some((c) => types?.[String(c.type)]?.role === 'dust');
  const flat = galaxy !== undefined && !hasHeight(galaxy);
  const { ref: room, width } = useElementSize();
  const narrow = width > 0 && width < NARROW;
  const layoutKey = narrow ? NARROW_LAYOUT_KEY : LAYOUT_KEY;
  const [scale, setScale] = useState<Scale>('sqrt');
  // (the field: null, the whole)
  const [field, setField] = useState<Field | null>(null);
  const zoomOf = (orientation: Orientation): KeptZoom => {
    const [cx, cy] = field?.middles[orientation] ?? [0.5, 0.5];
    return {
      view: field && { side: field.side, cx, cy },
      onView: (view) =>
        setField(
          (was) =>
            view && {
              side: view.side,
              middles: { ...was?.middles, [orientation]: [view.cx, view.cy] },
            },
        ),
    };
  };
  const data: ViewsData = {
    ...props,
    seenBy: seen,
    dusty,
    flat,
    render,
    error,
    scale,
    zoomOf,
    layoutKey,
  };
  const api = useRef<DockviewApi | null>(null);
  // (how many views there are)
  const [count, setCount] = useState(0);
  const isRendering = useIsFetching({ queryKey: ['view'] }) > 0;
  // (the galaxy is shown through the observation chosen: by the views that
  // are, or else by the first of it on the sky)
  const pick = (observation: string | null) => {
    const panels = (api.current?.panels ?? []).map((panel) => ({
      panel,
      view: panel.params?.view as ViewKind,
    }));
    if (observation !== null && !panels.some(({ view }) => view.kind === 'seen')) {
      const sky = panels.find(
        ({ view }) => view.kind === 'map' && view.orientation === 'sky',
      )?.panel;
      sky?.api.updateParameters({ view: { kind: 'seen' } });
    }
    onSeenBy(observation);
  };
  const addView = (kind: ViewKind) => {
    const dock = api.current;
    const last = dock?.panels.at(-1);
    dock?.addPanel({
      id: panelId(),
      component: 'view',
      params: { view: kind },
      title: titleOf(kind).title,
      ...(last
        ? {
            position: {
              referencePanel: last.id,
              direction: narrow ? ('below' as const) : ('right' as const),
            },
          }
        : {}),
    });
  };
  const onReady = (event: DockviewReadyEvent) => {
    api.current = event.api;
    const saved = preference<object | null>(layoutKey, isLayout, null);
    try {
      if (saved) event.api.fromJSON(saved as Parameters<DockviewApi['fromJSON']>[0]);
    } catch {
      event.api.clear();
    }
    if (event.api.panels.length === 0) applyPreset(event.api, '4', flat, narrow);
    setCount(event.api.panels.length);
    // (kept as it settles: a drag changes it many times)
    let timer: ReturnType<typeof setTimeout> | undefined;
    event.api.onDidLayoutChange(() => {
      setCount(event.api.panels.length);
      clearTimeout(timer);
      timer = setTimeout(() => setPreference(layoutKey, event.api.toJSON()), 500);
    });
  };
  if (galaxy === undefined) {
    return (
      <Picture label="The views" className="gv">
        <div className="gv-empty">
          {why === 'waiting' ? (
            <div className="gx-map-wait" />
          ) : (
            <p>{why === 'empty' ? 'No components yet' : 'The galaxy has an error'}</p>
          )}
        </div>
      </Picture>
    );
  }
  return (
    <ViewsContext.Provider value={data}>
      <Picture label="The views" className="gv" isStale={why === 'problems'}>
        <ToolBar
          end={
            <>
              {render && <WholeField render={render} zoom={zoomOf('sky')} />}
              <ToolMenu
                label="How the light is drawn"
                text="Display"
                width={190}
                entries={[
                  { section: 'Scale of the light' },
                  ...LIGHT_SCALES.map(({ value, label }) => ({
                    label,
                    current: value === scale,
                    onClick: () => setScale(value),
                  })),
                ]}
              />
              <span className="gv-seen">
                <span className="gv-name">Seen by</span>
                <ChoiceBox
                  label="The observation that sees the galaxy"
                  text={seen ?? 'No observation'}
                  faint={seen === null}
                  entries={[
                    { label: 'No observation', current: seen === null, onClick: () => pick(null) },
                    ...observations.map((name) => ({
                      label: name,
                      current: name === seen,
                      onClick: () => pick(name),
                    })),
                  ]}
                />
              </span>
            </>
          }
        >
          <span className="gv-name">Views</span>
          <Segments
            items={PRESETS.map((preset) => ({
              value: preset,
              label: preset,
              title: preset === '1' ? '1 view' : `${preset} views`,
            }))}
            value={PRESETS.find((preset) => Number(preset) === count) ?? null}
            onChange={(preset) => api.current && applyPreset(api.current, preset, flat, narrow)}
            onAgain={(preset) => api.current && applyPreset(api.current, preset, flat, narrow)}
            label="A preset of views"
          />
          <DropMenu
            label="Add a view"
            width={340}
            entries={viewEntries(null, data, addView)}
            target={<AddButton what="view" title="Add a view (drag its head to place it)" />}
          />
          {isolated !== null && (
            <TextTool title="Show all in the views" onClick={onShowAll}>
              {isolated} alone
              <ClearIcon />
            </TextTool>
          )}
          <span className="gv-status">
            {why === 'problems' ? (
              <BeforeError why="The galaxy has an error" />
            ) : (
              isRendering && 'Rendering…'
            )}
          </span>
        </ToolBar>
        {/* (the dock takes the size of its own element, the margin around it
            is its frame's, which scrolls a narrow one) */}
        <div className="gv-dock-frame" ref={room}>
          {width > 0 && (
            <PaneToolsProvider>
              <div
                className="gv-dock"
                style={narrow ? { minHeight: count * LEAST_HEIGHT } : undefined}
              >
                <DockviewReact
                  key={layoutKey}
                  theme={{ name: 'studio', className: 'dockview-theme-studio', gap: 8 }}
                  components={{ view: ViewBody }}
                  defaultTabComponent={ViewHead}
                  singleTabMode="fullwidth"
                  onReady={onReady}
                />
              </div>
            </PaneToolsProvider>
          )}
        </div>
      </Picture>
    </ViewsContext.Provider>
  );
}

// The field of the maps of the views, as those of every viewer (see
// MapField), of the whole of them (that of the render given)
function WholeField({ render, zoom: kept }: { render: GalaxyRender; zoom: KeptZoom }) {
  const zoom = useZoom(PIXELS, PIXELS, 1, kept);
  return (
    <MapField
      look={{
        zoom,
        frame: frameAbout(render.centre, (render.step * render.size) / PIXELS, [PIXELS, PIXELS]),
      }}
    />
  );
}

const ORIENTATIONS: Record<Orientation, string> = {
  sky: 'On the sky',
  'face-on': 'Face-on',
  'edge-on': 'Edge-on',
};

// Why a flat galaxy is not drawn edge-on
const FLAT = 'Its disks are thin: edge-on, a line';

// The title of a view, and what is said beside it: what sees it, of a
// view through an observation; that the velocity of one face-on is the
// speed in the plane (there is none on the line of sight); and that its
// light in 3d is that before its dust dims it, if it has any
function titleOf(
  kind: ViewKind,
  seenBy: string | null = null,
  dusty = false,
): { title: string; small: string } {
  const undimmed = dusty ? 'without its dust' : '';
  switch (kind.kind) {
    case 'seen':
      return { title: 'As observed', small: seenBy ? `by ${seenBy}` : '' };
    case 'map':
      return {
        title: ORIENTATIONS[kind.orientation],
        small:
          kind.orientation === 'face-on' && kind.quantity === 'velocity'
            ? 'speed in the plane'
            : '',
      };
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

// The entry of the menu that a view is of, whatever its own switches show
// (e.g. the quantity of a map)
function entryKey(kind: ViewKind): string {
  if (kind.kind === 'map') return `map ${kind.orientation}`;
  if (kind.kind === 'extra') return `extra ${kind.name} ${JSON.stringify(kind.ids)}`;
  return kind.kind;
}

// The menu of what a view shows: through the observation, the galaxy
// itself, the extra outputs of the library
function viewEntries(
  current: ViewKind | null,
  data: ViewsData,
  choose: (kind: ViewKind) => void,
): MenuEntry[] {
  const entry = (
    label: string,
    description: string,
    kind: ViewKind,
    disabled = false,
  ): MenuEntry => {
    const isCurrent = current !== null && entryKey(kind) === entryKey(current);
    return {
      label,
      description,
      current: isCurrent,
      disabled,
      onClick: () => isCurrent || choose(kind),
    };
  };
  const extras = (data.render?.extras ?? []).filter((x) => x.ndim >= 1 && x.ndim <= 3);
  return [
    { section: data.seenBy ? `Through ${data.seenBy}` : 'Through an observation' },
    entry(
      'As observed',
      data.seenBy
        ? 'Its cube or maps, as the observation records them: channels, spectra, moments'
        : 'Choose what sees the galaxy, under Seen by',
      { kind: 'seen' },
      !data.seenBy,
    ),
    { section: 'The galaxy itself' },
    entry('On the sky', 'Light, velocity and dispersion, at the orientation of its parameters', {
      kind: 'map',
      orientation: 'sky',
      quantity: 'light',
    }),
    entry('Face-on', 'Light, velocity (its motions in its plane) and dispersion', {
      kind: 'map',
      orientation: 'face-on',
      quantity: 'light',
    }),
    entry(
      'Edge-on',
      data.flat ? FLAT : 'Light, velocity and dispersion',
      { kind: 'map', orientation: 'edge-on', quantity: 'light' },
      data.flat,
    ),
    entry('Profiles', 'Every trait along the radius: speeds, dispersion, density, orientation', {
      kind: 'profiles',
      quantity: 'speed',
    }),
    entry('Mass model', 'The circular speeds of its mass and of each part', { kind: 'mass' }),
    entry('Slices of the light', 'Its light in 3d, at heights above its plane', { kind: 'slices' }),
    entry('In 3d', 'Its light as a volume to turn', { kind: '3d' }),
    entry(
      'Position–velocity',
      'Its cube along a slit through its centre, on the major or the minor axis of its main component, with its rotation over it',
      { kind: 'pv', axis: 'major' },
    ),
    ...(extras.length ? [{ section: 'Extra outputs of the library' } as MenuEntry] : []),
    ...extras.map((x) =>
      entry(extraLabel(x), x.description, {
        kind: 'extra',
        name: x.name,
        ids: x.ids,
        title: extraLabel(x),
      }),
    ),
  ];
}

// An extra output by its title and what it is of (e.g. its component)
function extraLabel(extra: ExtraOutputInfo): string {
  const of = extra.ids.component ?? (extra.name.startsWith('total_') ? 'all' : null);
  return of ? `${extra.title} · ${of}` : extra.title;
}

// The head of a view: what it shows (a menu), the switches of its kind
// (e.g. light, velocity, dispersion; when the head is narrow, a menu of
// them) and, as the view is pointed at, the tools of what it shows (see
// PaneTools) and what maximises and closes it
function ViewHead(props: IDockviewPanelHeaderProps<{ view: ViewKind }>) {
  const data = useViews();
  const kind = shownKind(props.params.view, data.seenBy);
  const isMaximized = props.api.isMaximized();
  const choose = (next: ViewKind) => {
    props.api.updateParameters({ view: next });
    props.api.setTitle(titleOf(next).title);
    // (what a view shows is of the arrangement kept, but not a change of
    // its layout: kept here)
    setPreference(data.layoutKey, props.containerApi.toJSON());
  };
  const { title, small } = titleOf(kind, data.seenBy, data.dusty);
  // (the choices of its kind: their labels, and what each makes)
  const choices: { label: string; kind: ViewKind }[] =
    kind.kind === 'map'
      ? QUANTITIES.map(({ value, label }) => ({ label, kind: { ...kind, quantity: value } }))
      : kind.kind === 'pv'
        ? (['major', 'minor'] as const).map((axis) => ({
            label: axis === 'major' ? 'Major axis' : 'Minor axis',
            kind: { ...kind, axis },
          }))
        : kind.kind === 'profiles'
          ? PROFILE_QUANTITIES.map(({ value, label }) => ({
              label,
              kind: { ...kind, quantity: value },
            }))
          : [];
  const chosen = choices.find(
    (choice) => JSON.stringify(choice.kind) === JSON.stringify(kind),
  )?.label;
  return (
    <div
      className="gv-head"
      data-max={isMaximized || undefined}
      onPointerDown={(event) =>
        (event.target as HTMLElement).closest('button, label') && event.stopPropagation()
      }
    >
      <DropMenu
        label="What the view shows"
        width={340}
        entries={viewEntries(kind, data, choose)}
        target={
          <button type="button" className="gv-pick">
            {title}
            <Caret />
          </button>
        }
      />
      <small>{small}</small>
      {chosen !== undefined && (
        <>
          <span className="gv-switches">
            <Segments
              small
              items={choices.map(({ label }) => ({ value: label, label }))}
              value={chosen}
              onChange={(label) => choose(choices.find((choice) => choice.label === label)!.kind)}
              label="What of it the view shows"
            />
          </span>
          <span className="gv-switch-menu">
            <ToolMenu
              label="What of it the view shows"
              text={chosen}
              width={160}
              entries={choices.map((choice) => ({
                label: choice.label,
                current: choice.label === chosen,
                onClick: () => choose(choice.kind),
              }))}
            />
          </span>
        </>
      )}
      <span className="gv-tools">
        <PaneToolsPlace pane={props.api.id} />
        <ToolButton
          label={isMaximized ? 'Back to the views' : 'Maximise it'}
          pressed={isMaximized || undefined}
          onClick={() => (isMaximized ? props.api.exitMaximized() : props.api.maximize())}
        >
          <svg className="tool-sign" viewBox="0 0 16 16" aria-hidden="true">
            <path
              d={
                isMaximized
                  ? 'M13.5 2.5L9.5 6.5M9.5 3v3.5H13M2.5 13.5l4-4M3 9.5h3.5V13'
                  : 'M9.5 6.5l4-4M10 2.5h3.5V6M6.5 9.5l-4 4M2.5 10v3.5H6'
              }
            />
          </svg>
        </ToolButton>
        <ToolButton label="Close it" onClick={() => props.api.close()}>
          <ClearIcon />
        </ToolButton>
      </span>
    </div>
  );
}

const QUANTITIES: { value: Quantity; label: string }[] = [
  { value: 'light', label: 'Light' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];

// The body of a view: what it shows
function ViewBody(props: IDockviewPanelProps<{ view: ViewKind }>) {
  const data = useViews();
  const kind = shownKind(props.params.view, data.seenBy);
  return (
    <PaneScope pane={props.api.id}>
      <div className="gv-body">
        {data.galaxy && <ViewContent kind={kind} data={data} galaxy={data.galaxy} />}
      </div>
    </PaneScope>
  );
}

function ViewContent({ kind, data, galaxy }: { kind: ViewKind; data: ViewsData; galaxy: Options }) {
  const colours = coloursOf(data.components);
  const massColours = coloursOf(data.mass);
  // (a galaxy without components, of mass alone, emits no light: its
  // curves only)
  if (componentsOf(galaxy).length === 0 && kind.kind !== 'profiles' && kind.kind !== 'mass')
    return <p className="gv-note">No components, no light</p>;
  switch (kind.kind) {
    case 'seen':
      return (
        data.seenBy && (
          <SeenView
            project={data.project}
            galaxy={galaxy}
            properties={data.properties}
            observation={data.seenBy}
            render={data.render}
          />
        )
      );
    case 'map':
      if (kind.orientation === 'edge-on' && data.flat) return <p className="gv-note">{FLAT}</p>;
      return (
        <RenderMap
          project={data.project}
          galaxy={galaxy}
          properties={data.properties}
          orientation={kind.orientation}
          quantity={kind.quantity}
          isolated={data.isolated}
          scale={data.scale}
          zoom={data.zoomOf(kind.orientation)}
          kpcPerArcsec={data.kpcPerArcsec}
        />
      );
    case 'profiles':
      if (data.error) return <ViewError message={data.error.message} />;
      return (
        <Profiles
          render={data.render}
          quantity={kind.quantity}
          options={galaxy}
          colours={colours}
          massColours={massColours}
          rings={data.rings}
        />
      );
    case 'mass':
      if (data.error) return <ViewError message={data.error.message} />;
      return data.render ? (
        <CurvePlot
          curves={massCurves(data.render, colours, massColours)}
          radius={data.render.curves.radius ?? []}
          rings={data.rings}
          unit="km/s"
          empty="No mass"
        />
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
function PVView({
  data,
  galaxy,
  axis,
}: {
  data: ViewsData;
  galaxy: Options;
  axis: 'major' | 'minor';
}) {
  const cube = useGalaxyCube(data.project, galaxy, data.properties, 'sky', 128);
  const pa = (cube.data?.placement.posa ?? 0) + (axis === 'minor' ? 90 : 0);
  // (through the middle of the cube, which is about the galaxy)
  const pv = usePV(cube.data?.path, 0, pa, null);
  const error = cube.error ?? pv.error;
  if (error) return <ViewError message={error.message} />;
  if (!pv.data) return <div className="gx-map-wait" />;
  const rotation = axis === 'major' ? cube.data?.rotation : null;
  const model = rotation
    ? rotation.positions.map((position, i) => ({ position, velocity: rotation.velocities[i] }))
    : null;
  return <PVPlot pv={pv.data} model={model} scale={data.scale} />;
}

const ORIGIN: [number, number] = [0, 0];

function SlicesView({ data, galaxy }: { data: ViewsData; galaxy: Options }) {
  const volume = useGalaxyVolume(data.project, galaxy, data.properties, 96);
  return (
    <Slices
      volume={volume.data}
      error={volume.error}
      scale={data.scale}
      zoom={data.zoomOf('face-on')}
      centre={data.render?.centre ?? ORIGIN}
      kpcPerArcsec={data.kpcPerArcsec}
    />
  );
}

function Volume3DView({ data, galaxy }: { data: ViewsData; galaxy: Options }) {
  const volume = useGalaxyVolume(data.project, galaxy, data.properties, 96);
  return <VolumeView volume={volume.data} error={volume.error} />;
}

// An extra output of the library: a map (of an image, or of a cube along
// its depth, summed), or a curve
function ExtraView({
  data,
  galaxy,
  extra,
}: {
  data: ViewsData;
  galaxy: Options;
  extra: { name: string; ids: Record<string, string> };
}) {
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
      for (let z = 0; z < nz; z++)
        for (let i = 0; i < nx * ny; i++)
          values[i] += Number.isFinite(e.values[z * nx * ny + i]) ? e.values[z * nx * ny + i] : 0;
    }
    let low = Infinity;
    let high = -Infinity;
    for (const v of values)
      if (Number.isFinite(v)) [low, high] = [Math.min(low, v), Math.max(high, v)];
    return {
      kind: 'map' as const,
      values,
      nx,
      ny,
      range: (low <= high ? [low, high === low ? low + 1 : high] : [0, 1]) as [number, number],
      unit: unitText(e.unit),
      frame: frameAbout(e.centre, e.step, [nx, ny]),
    };
  }, [rendered.data]);
  if (rendered.error) return <ViewError message={rendered.error.message} />;
  if (!shown) return <div className="gx-map-wait" />;
  if (shown.kind === 'curve') {
    return (
      <CurvePlot
        curves={[
          {
            name: 'extra',
            label: rendered.data?.title ?? '',
            colour: 'accent',
            values: shown.values,
          },
        ]}
        radius={shown.values.map((_, i) => i)}
        unit={unitText(rendered.data?.unit)}
        empty="No values"
        across={ELEMENTS}
      />
    );
  }
  return (
    <ExtraMap
      map={shown}
      name={extra.name}
      title={rendered.data?.title ?? extra.name}
      data={data}
    />
  );
}

// (an output of one axis, e.g. of a value per ring, along its elements)
const ELEMENTS = { name: 'element', unit: '' };

interface MapOfExtra {
  values: Float32Array;
  nx: number;
  ny: number;
  range: [number, number];
  unit: string;
  frame: SkyFrame;
}

function ExtraMap({
  map,
  name,
  title,
  data,
}: {
  map: MapOfExtra;
  name: string;
  title: string;
  data: ViewsData;
}) {
  const look = useMapLook([map.ny, map.nx], map.frame, undefined, data.zoomOf('sky'));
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
        kpcPerArcsec={data.kpcPerArcsec}
      />
      <PaneTools>
        <SelectTools look={look} />
      </PaneTools>
    </div>
  );
}
