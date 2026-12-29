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
import { createContext, useContext, useMemo, useRef, useState } from 'react';
import { coloursOf, type Part } from '@/entities/galaxy/colours';
import { componentsOf } from '@/entities/galaxy/components';
import { massCurves } from '@/entities/galaxy/curves';
import {
  useGalaxyCurves,
  useGalaxyExtra,
  useGalaxyMaps,
  useGalaxyVolume,
  type GalaxyExtra,
  type GalaxyPicture,
  type GalaxyToDraw,
} from '@/entities/galaxy/queries';
import { useEvaluation, useView } from '@/entities/evaluation/queries';
import { useLibrary } from '@/entities/library/queries';
import { preference, setPreference } from '@/shared/api/preferences';
import type { ExtraOutput, GalaxyCurves } from '@/shared/api/contract';
import { extentOf } from '@/shared/lib/series';
import { frameAbout, type SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useLastAnswer } from '@/shared/lib/useLast';
import type { Scale } from '@/shared/map/scale';
import { MapField } from '@/shared/map/MapTools';
import { useMapLook } from '@/shared/map/useMapLook';
import { useZoom, type KeptZoom } from '@/shared/map/useZoom';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { Segments } from '@/shared/ui/field/Segments';
import { Select } from '@/shared/ui/field/Select';
import { ClearIcon } from '@/shared/ui/icons/icons';
import { Caret, MaximizeSign, RestoreSign } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { Empty } from '@/shared/ui/state/Empty';
import { Waiting } from '@/shared/ui/state/Waiting';
import { BeforeError } from '@/shared/ui/view/FigureTitle';
import { Picture } from '@/shared/ui/view/Picture';
import { ToolBar, ToolMenu } from '@/shared/ui/view/ToolBar';
import { KeptView } from './KeptView';
import { LIGHT_SCALES } from './light';
import { PaneScope, PaneToolsPlace, PaneToolsProvider } from './paneTools';
import { Profiles, PROFILE_QUANTITIES, type ProfileQuantity } from './Profiles';
import { PVPlot } from './PV';
import { SeenView } from './Seen';
import viewBody from './ViewBody.module.css';
import { hasHeight, RenderMap, type Orientation, type Quantity } from './Viewer';
import viewHead from './ViewHead.module.css';
import { ViewMap } from './ViewMap';
import styles from './Views.module.css';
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
  galaxy: GalaxyToDraw | undefined;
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
  // Its curves, and why there are none now
  curves: GalaxyCurves | undefined;
  error: Error | null;
  // The galaxy as seen, small: the whole field of its maps, and the extra
  // outputs of its evaluation
  seen: GalaxyPicture | undefined;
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

// What the views ask for, by the first word of its key
const DRAWN = new Set<unknown>(['draft', 'evaluation', 'view-of']);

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
  'dusty' | 'flat' | 'curves' | 'error' | 'seen' | 'scale' | 'zoomOf' | 'layoutKey'
> {
  onSeenBy: (observation: string | null) => void;
  // (all the components again, not one alone)
  onShowAll: () => void;
}

export function Views(props: ViewsProps) {
  const { galaxy, observations, isolated, why, onSeenBy, onShowAll } = props;
  const seenBy = props.seenBy !== null && observations.includes(props.seenBy) ? props.seenBy : null;
  const { data: curves, error } = useLastAnswer(useGalaxyCurves(galaxy ?? null));
  const { data: seen } = useLastAnswer(
    useGalaxyMaps(galaxy ? { ...galaxy, view: 'sky', size: 64 } : null),
  );
  const types = useLibrary().data?.component_types;
  const dusty = componentsOf(galaxy?.content ?? {}).some(
    (c) => types?.[String(c.type)]?.role === 'dust',
  );
  const flat = galaxy !== undefined && !hasHeight(galaxy.content);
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
    seenBy,
    dusty,
    flat,
    curves,
    error,
    seen,
    scale,
    zoomOf,
    layoutKey,
  };
  const api = useRef<DockviewApi | null>(null);
  // (how many views there are)
  const [count, setCount] = useState(0);
  const isRendering = useIsFetching({ predicate: ({ queryKey: [what] }) => DRAWN.has(what) }) > 0;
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
      <Picture label="The views" className={styles.views}>
        {why === 'waiting' ? (
          <Waiting className={styles.waiting} />
        ) : (
          <Empty>{why === 'empty' ? 'No components yet' : 'The galaxy has an error'}</Empty>
        )}
      </Picture>
    );
  }
  return (
    <ViewsContext.Provider value={data}>
      <Picture label="The views" className={styles.views} stale={why === 'problems'}>
        <ToolBar
          end={
            <>
              {seen && <WholeField seen={seen} zoom={zoomOf('sky')} />}
              <ToolMenu
                side="end"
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
              <span className={styles.seen}>
                <span className={styles.name}>Seen by</span>
                <Select
                  label="The observation that sees the galaxy"
                  value={seenBy}
                  options={[
                    { value: null, label: 'No observation' },
                    ...observations.map((name) => ({ value: name, label: name })),
                  ]}
                  onChange={pick}
                />
              </span>
            </>
          }
        >
          <span className={styles.name}>Views</span>
          <Segments
            options={PRESETS.map((preset) => ({
              value: preset,
              label: preset,
              title: preset === '1' ? '1 view' : `${preset} views`,
            }))}
            value={PRESETS.find((preset) => Number(preset) === count) ?? null}
            onChange={(preset) => api.current && applyPreset(api.current, preset, flat, narrow)}
            onRepeat={(preset) => api.current && applyPreset(api.current, preset, flat, narrow)}
            label="A preset of views"
          />
          <Menu
            label="Add a view"
            width={340}
            entries={viewEntries(null, data, addView)}
            target={<AddButton what="view" title="Add a view (drag its head to place it)" />}
          />
          {isolated !== null && (
            <Button kind="framed" title="Show all in the views" onClick={onShowAll}>
              {isolated} alone
              <ClearIcon />
            </Button>
          )}
          <span className={styles.status}>
            {why === 'problems' ? (
              <BeforeError why="The galaxy has an error" />
            ) : (
              isRendering && 'Rendering…'
            )}
          </span>
        </ToolBar>
        {/* (the dock takes the size of its own element, the margin around it
            is its frame's, which scrolls a narrow one) */}
        <div className={styles.frame} ref={room}>
          {width > 0 && (
            <PaneToolsProvider>
              <div
                className={styles.dock}
                style={narrow ? { minHeight: count * LEAST_HEIGHT } : undefined}
              >
                <DockviewReact
                  key={layoutKey}
                  theme={{ name: 'studio', className: styles.theme, gap: 8 }}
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
// MapField), of the whole of them (that of the galaxy as seen)
function WholeField({ seen, zoom: kept }: { seen: GalaxyPicture; zoom: KeptZoom }) {
  const zoom = useZoom(PIXELS, PIXELS, 1, kept);
  return (
    <MapField
      look={{
        zoom,
        frame: frameAbout(seen.centre, (seen.pixel_scale * seen.size) / PIXELS, [PIXELS, PIXELS]),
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
  const extras = (data.seen?.extras ?? []).filter((x) => x.ndim >= 1 && x.ndim <= 3);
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
function extraLabel(extra: ExtraOutput): string {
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
      className={viewHead.head}
      data-max={isMaximized || undefined}
      onPointerDown={(event) =>
        (event.target as HTMLElement).closest('button, label') && event.stopPropagation()
      }
    >
      <Menu
        label="What the view shows"
        width={340}
        entries={viewEntries(kind, data, choose)}
        target={
          <button type="button" className={viewHead.pick}>
            {title}
            <Caret />
          </button>
        }
      />
      <small>{small}</small>
      {chosen !== undefined && (
        <>
          <span className={viewHead.switches}>
            <Segments
              size="small"
              options={choices.map(({ label }) => ({ value: label, label }))}
              value={chosen}
              onChange={(label) => choose(choices.find((choice) => choice.label === label)!.kind)}
              label="What of it the view shows"
            />
          </span>
          <span className={viewHead.switchMenu}>
            <ToolMenu
              side="end"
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
      <span className={viewHead.tools}>
        <PaneToolsPlace pane={props.api.id} />
        <IconButton
          label={isMaximized ? 'Back to the views' : 'Maximise it'}
          pressed={isMaximized || undefined}
          onClick={() => (isMaximized ? props.api.exitMaximized() : props.api.maximize())}
        >
          {isMaximized ? <RestoreSign /> : <MaximizeSign />}
        </IconButton>
        <IconButton label="Close it" onClick={() => props.api.close()}>
          <ClearIcon />
        </IconButton>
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
      <div className={viewBody.body}>
        {data.galaxy && <ViewContent kind={kind} data={data} galaxy={data.galaxy} />}
      </div>
    </PaneScope>
  );
}

function ViewContent({
  kind,
  data,
  galaxy,
}: {
  kind: ViewKind;
  data: ViewsData;
  galaxy: GalaxyToDraw;
}) {
  const colours = coloursOf(data.components);
  const massColours = coloursOf(data.mass);
  // (a galaxy without components, of mass alone, emits no light: its
  // curves only)
  if (componentsOf(galaxy.content).length === 0 && kind.kind !== 'profiles' && kind.kind !== 'mass')
    return <Empty>No components, no light</Empty>;
  switch (kind.kind) {
    case 'seen':
      return (
        data.seenBy && <SeenView key={data.seenBy} galaxy={galaxy} observation={data.seenBy} />
      );
    case 'map':
      if (kind.orientation === 'edge-on' && data.flat) return <Empty>{FLAT}</Empty>;
      return (
        <RenderMap
          galaxy={galaxy}
          orientation={kind.orientation}
          quantity={kind.quantity}
          isolated={data.isolated}
          scale={data.scale}
          zoom={data.zoomOf(kind.orientation)}
          kpcPerArcsec={data.kpcPerArcsec}
        />
      );
    case 'profiles':
      return (
        <KeptView of={data.curves} error={data.error}>
          {(drawn) => (
            <Profiles
              drawn={drawn}
              quantity={kind.quantity}
              options={galaxy.content}
              colours={colours}
              massColours={massColours}
              rings={data.rings}
            />
          )}
        </KeptView>
      );
    case 'mass':
      return (
        <KeptView of={data.curves} error={data.error}>
          {({ curves, radii }) => (
            <CurvePlot
              curves={massCurves(curves, colours, massColours)}
              radius={radii}
              rings={data.rings}
              unit="km/s"
              empty="No mass"
            />
          )}
        </KeptView>
      );
    case 'slices':
      return <SlicesView data={data} galaxy={galaxy} />;
    case '3d':
      return <Volume3DView galaxy={galaxy} />;
    case 'pv':
      return <PVView data={data} galaxy={galaxy} axis={kind.axis} />;
    case 'extra':
      return <ExtraView key={entryKey(kind)} data={data} galaxy={galaxy} extra={kind} />;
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
  galaxy: GalaxyToDraw;
  axis: 'major' | 'minor';
}) {
  const cube = useLastAnswer(useEvaluation({ kind: 'galaxy', ...galaxy, view: 'sky', size: 128 }));
  const pv = useLastAnswer(
    useView(cube.data ?? null, {
      view: 'pv',
      item: null,
      kinds: ['model'],
      position_angle: (cube.data?.placement?.position_angle ?? 0) + (axis === 'minor' ? 90 : 0),
      // (the middle of the cube, which is about the galaxy)
      centre_pixel: null,
      width: 1,
    }),
  );
  const rotation = axis === 'major' ? cube.data?.rotation : null;
  const model = rotation
    ? rotation.positions.map((position, i) => ({ position, velocity: rotation.velocities[i] }))
    : null;
  return (
    <KeptView of={pv.data?.of.model} error={cube.error ?? pv.error}>
      {(diagram) => <PVPlot pv={diagram} model={model} scale={data.scale} />}
    </KeptView>
  );
}

const ORIGIN: [number, number] = [0, 0];

// The voxels across the light in 3d
const VOXELS = 96;

function SlicesView({ data, galaxy }: { data: ViewsData; galaxy: GalaxyToDraw }) {
  const light = useLastAnswer(useGalaxyVolume({ ...galaxy, size: VOXELS }));
  return (
    <KeptView of={light.data} error={light.error}>
      {(volume) => (
        <Slices
          volume={volume}
          scale={data.scale}
          zoom={data.zoomOf('face-on')}
          centre={data.seen?.centre ?? ORIGIN}
          kpcPerArcsec={data.kpcPerArcsec}
        />
      )}
    </KeptView>
  );
}

function Volume3DView({ galaxy }: { galaxy: GalaxyToDraw }) {
  const light = useLastAnswer(useGalaxyVolume({ ...galaxy, size: VOXELS }));
  return (
    <KeptView of={light.data} error={light.error}>
      {(volume) => <VolumeView volume={volume} />}
    </KeptView>
  );
}

// An extra output of the library
function ExtraView({
  data,
  galaxy,
  extra,
}: {
  data: ViewsData;
  galaxy: GalaxyToDraw;
  extra: { name: string; ids: Record<string, string> };
}) {
  const { name, ids } = extra;
  const { data: output, error } = useLastAnswer(
    useGalaxyExtra({ ...galaxy, name, ids, view: 'sky', size: 128 }),
  );
  return (
    <KeptView of={output} error={error}>
      {(output) => <ExtraPicture extra={output} name={name} data={data} />}
    </KeptView>
  );
}

// It as a map (of an image, or of a cube along its depth, summed), or a curve
function ExtraPicture({
  extra: e,
  name,
  data,
}: {
  extra: GalaxyExtra;
  name: string;
  data: ViewsData;
}) {
  const shown = useMemo(() => {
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
    const [low, high] = extentOf(values) ?? [0, 1];
    return {
      kind: 'map' as const,
      values,
      nx,
      ny,
      range: [low, high === low ? low + 1 : high] as [number, number],
      unit: unitText(e.output.unit),
      frame: frameAbout(e.centre, e.pixel_scale, [nx, ny]),
    };
  }, [e]);
  if (shown.kind === 'curve') {
    return (
      <CurvePlot
        curves={[
          {
            name: 'extra',
            label: e.output.title,
            colour: 'accent',
            values: shown.values,
          },
        ]}
        radius={shown.values.map((_, i) => i)}
        unit={unitText(e.output.unit)}
        empty="No values"
        across={ELEMENTS}
      />
    );
  }
  return <ExtraMap map={shown} name={name} title={e.output.title} data={data} />;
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
    <ViewMap
      look={look}
      map={map}
      colours={{
        range: map.range,
        diverging: map.unit === 'km/s' && name.startsWith('v'),
        stretchKey: `extra/${name}`,
      }}
      isRender
      label={title}
      kpcPerArcsec={data.kpcPerArcsec}
    />
  );
}
