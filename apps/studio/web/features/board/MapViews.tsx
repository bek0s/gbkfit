// The views of maps of a board (see Board): the moments of the cubes of an
// observation, for the eye only, and the maps of moment maps or of an
// image, which are what is fitted, with a cut across them. Of each map, a
// block: its name, and under it the data, the models and their residuals,
// side by side, with their colour bars. The wheel rolls the page: the field
// is that of the tools.
import { useState, type ReactNode } from 'react';
import { mapUnit, SNR } from '@/features/viewers/CubeViewer';
import { LinePick, lineShown } from '@/features/viewers/LinePick';
import { useMaps, useMomentsOf } from '@/shared/api/queries';
import { short } from '@/shared/lib/format';
import { directionOf, skyAlong, type SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { ColourBar } from '@/shared/map/ColourBar';
import { CutEnds, CutLine } from '@/shared/map/CutLine';
import { MapFigure } from '@/shared/map/MapFigure';
import type { Sky } from '@/shared/map/SkyMarks';
import { alongCut, angleOf, cutThrough, type Line, type Pixel } from '@/shared/map/cut';
import { robustRange, type Colours } from '@/shared/map/range';
import { ProfilePlot } from '@/shared/plot/ProfilePlot';
import { Segments } from '@/shared/ui/field/Segments';
import { Failure } from '@/shared/ui/state/Note';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import type { Room } from './layout';
import { linesOf } from './lines';
import {
  cubeOf,
  differenceOf,
  middleOf,
  pixelAt,
  picturedOf,
  placeText,
  residualRange,
  subjectOf,
  type BoardModel,
  type ItemArrays,
  type ObservedArray,
} from './model';
import {
  BlockHead,
  BoardBar,
  BoardBody,
  BoardReadout,
  captionOf,
  layoutIn,
  onSky,
  Pictures,
  ResidualBar,
  shownMode,
  slotAbout,
  slotLabel,
  slotName,
  slotsOf,
  useBoardColours,
  valueAt,
  type ViewProps,
} from './parts';

// A kind of map of the models and of their data (e.g. the velocity): its
// key, its title, its unit, whether it is of velocities (its colours then
// diverge about the systemic one, see middleOf), the data and their errors,
// and of each model its map and its residuals: over the noise (none of
// moments) and the data minus it
interface MapKind {
  key: string;
  title: string;
  unit: string;
  velocity: boolean;
  data?: Float32Array;
  error?: Float32Array;
  models: { model?: Float32Array; residual?: Float32Array; difference?: Float32Array }[];
}

// The pixel under the pointer, and the block whose map it is on
type Hover = { block: string; at: Pixel } | null;

// The height of the plot along a cut, with its name (px)
const ALONG = 268;

// ---------------------------------------------------------------------------
// A block

// The maps of a kind; over: what goes over each in its pixels, and in its
// box; item: the arrays that they are of (whether they have data, and
// residuals over the noise)
export function MapBlock({
  kind,
  item,
  room,
  models,
  several,
  field,
  state,
  onState,
  sky,
  hover,
  onHover,
  lines,
  children,
}: Pick<ViewProps, 'models' | 'several' | 'field' | 'state' | 'onState'> & {
  kind: MapKind;
  item: ItemArrays;
  room: Room;
  sky: Sky | null;
  hover: Hover;
  onHover: (hover: Hover) => void;
  lines?: ReactNode;
  children?: ReactNode;
}) {
  const [nx, ny] = item.model.shape;
  const colours = useBoardColours(`map/${kind.key}`);
  const mode = shownMode(item, state.mode);
  const slots = slotsOf(models, {
    data: item.data !== undefined,
    residual: () => item.data !== undefined,
  });
  const { side, layout } = layoutIn(room, slots, several, true);
  const base = kind.data ?? kind.models[0]?.model;
  const spanned: Colours = !kind.velocity
    ? 'sequential'
    : base
      ? middleOf(base, subjectOf(models))
      : 'median';
  const range = base ? robustRange(base, spanned) : null;
  const mapOf = ({
    kind: which,
    model,
  }: {
    kind: 'data' | 'model' | 'residual';
    model: number;
  }) => {
    if (which === 'data') return kind.data;
    const maps = kind.models[model];
    return which === 'model' ? maps?.model : mode === 'sigma' ? maps?.residual : maps?.difference;
  };
  return (
    <section>
      <BlockHead title={kind.title} />
      <Pictures
        layout={layout}
        side={side}
        slots={slots}
        picture={(slot, isFirst) => (
          <MapFigure
            title={slotName(slot, models, several)}
            about={slotAbout(slot, models, several, mode, mapOf(slot))}
            values={mapOf(slot)}
            shape={[ny, nx]}
            range={slot.kind === 'residual' ? residualRange(mode, range) : range}
            diverging={slot.kind === 'residual' || kind.velocity}
            size={[side, side]}
            zoom={{ of: field.zoom, wheel: false }}
            sky={isFirst ? sky : null}
            {...(slot.kind === 'residual' ? colours.residual : colours.values)}
            cursor={hover?.at ?? null}
            onCursor={(at) => onHover(at && { block: kind.key, at })}
            label={`${slotLabel(slot, models)}, ${kind.title.toLowerCase()}`}
            lines={lines}
          >
            {children}
          </MapFigure>
        )}
        bar={
          <ColourBar range={range} diverging={kind.velocity} unit={kind.unit} {...colours.values} />
        }
        residualBar={
          item.data && (
            <ResidualBar
              item={item}
              mode={mode}
              onMode={(next) => onState({ mode: next })}
              data={range}
              unit={kind.unit}
              colours={colours.residual}
            />
          )
        }
      />
      {hover?.block === kind.key && (
        <BoardReadout
          place={[placeText(field.frame, hover.at), kind.title.toLowerCase()]}
          data={item.data && (valueAt(kind.data, nx, hover.at) ?? NaN)}
          error={valueAt(kind.error, nx, hover.at)}
          models={models.map((model, m) => ({
            model,
            value: valueAt(kind.models[m]?.model, nx, hover.at),
            sigma: mode === 'sigma' ? valueAt(kind.models[m]?.residual, nx, hover.at) : undefined,
          }))}
          unit={kind.unit}
        />
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Moments

const MOMENTS = [
  { key: 'flux', title: 'Intensity' },
  { key: 'velocity', title: 'Velocity' },
  { key: 'dispersion', title: 'Dispersion' },
] as const;

// The moments of a cube, for the eye only: of the data, of their signal,
// and of each model, where the data or it has signal (see
// model_moments_of of the server); about the line chosen, if there are
// several (of the model of the most: one without it has no moments); and
// what failed
export function useMomentKinds(
  models: BoardModel[],
  chosen: string | null,
): {
  item: ItemArrays;
  lines: string[];
  line: string | null;
  kinds: MapKind[];
  failed: string | null;
} {
  const lined = models.reduce((most, model) =>
    model.observed.lines.length > most.observed.lines.length ? model : most,
  );
  const { lines } = lined.observed;
  const line = lineShown(lines, chosen);
  const item = cubeOf(lined.items);
  const {
    moments: [data, ...rest],
    error,
  } = useMomentsOf(
    [
      { path: item.data?.path, snr: SNR, data: null, error: item.error?.path ?? null },
      ...models.map((model) => ({
        path:
          line === null || model.observed.lines.includes(line)
            ? cubeOf(model.items).model.path
            : undefined,
        snr: item.data ? SNR : 0,
        data: item.data?.path ?? null,
        error: item.error?.path ?? null,
      })),
    ],
    line,
    picturedOf(models),
  );
  const kinds = MOMENTS.map(({ key, title }): MapKind => {
    const of = (maps: typeof data) => maps?.get(key);
    const measured = of(data);
    return {
      key,
      title,
      velocity: key === 'velocity',
      unit: mapUnit(key, item.model.unit || null),
      data: measured,
      models: rest.map((result, m) => {
        const model = of(result);
        return {
          model,
          difference:
            measured && model && !models[m].part ? differenceOf(measured, model) : undefined,
        };
      }),
    };
  });
  // (moments have no errors: the residuals are the data minus the model)
  return {
    item: { ...item, residual: undefined },
    lines,
    line,
    kinds: partsWhereLit(models, 'flux', kinds),
    failed: error?.message ?? null,
  };
}

export function MomentsView(props: ViewProps) {
  const { models, marks, onMarks, field } = props;
  const { item, lines, line, kinds, failed } = useMomentKinds(models, marks.line);
  const [hover, setHover] = useState<Hover>(null);
  const sky = onSky(models[0].observed, field.frame);
  return (
    <>
      <BoardBar field={field}>
        <LinePick lines={lines} chosen={line} onChoose={(chosen) => onMarks({ line: chosen })} />
        <span title={item.data && `Where the data or the model is above ${SNR}σ`}>
          {item.data ? 'Computed from the cube, not fitted' : 'Computed from the cube'}
        </span>
      </BoardBar>
      <BoardBody rolls caption={captionOf(models, props.several, false, false)}>
        {(room) =>
          failed ? (
            <Failure>{failed}</Failure>
          ) : (
            kinds.map((kind, i) => (
              <MapBlock
                key={kind.key}
                {...props}
                kind={kind}
                item={item}
                room={room}
                sky={i === 0 ? sky : null}
                hover={hover}
                onHover={setHover}
              />
            ))
          )
        }
      </BoardBody>
    </>
  );
}

// The least share of the light of the model, in a pixel, of a part of it
// alone whose velocities are shown there
const PART_SHARE = 0.01;

// The maps of models with those but of their light (of a key) of a part
// alone blank where it has next to none of the light (its velocities there
// are of a tail too faint to matter)
function partsWhereLit(models: BoardModel[], light: string, kinds: MapKind[]): MapKind[] {
  const lit = kinds.find((kind) => kind.key === light)?.models;
  const whole = lit?.[0].model;
  if (!lit || !whole || !models.some((model) => model.part)) return kinds;
  return kinds.map((kind) =>
    kind.key === light
      ? kind
      : {
          ...kind,
          models: kind.models.map((maps, m) =>
            models[m].part && maps.model && lit[m].model
              ? { model: whereLit(maps.model, lit[m].model, whole) }
              : maps,
          ),
        },
  );
}

// A map where a light is at least PART_SHARE of a whole (NaN elsewhere),
// kept with it, so that it is drawn once
const lits = new WeakMap<Float32Array, { whole: Float32Array; values: Float32Array }>();

function whereLit(values: Float32Array, light: Float32Array, whole: Float32Array): Float32Array {
  const kept = lits.get(values);
  if (kept?.whole === whole) return kept.values;
  const blanked = values.map((v, i) => (light[i] >= PART_SHARE * whole[i] ? v : NaN));
  lits.set(values, { whole, values: blanked });
  return blanked;
}

// ---------------------------------------------------------------------------
// Maps

// The titles of the maps of moment maps and images, by their items
const MAP_TITLES: Record<string, string> = {
  moment0: 'Intensity',
  moment1: 'Velocity',
  moment2: 'Dispersion',
  brightness: 'Light',
};

// The values of arrays of one channel of a picture, in their order
// (undefined until read, and of none; of: see picturedOf)
export function useArrays(
  arrays: (ObservedArray | undefined)[],
  of: string,
): (Float32Array | undefined)[] {
  const given = arrays.filter((array) => array !== undefined);
  const values = useMaps(
    given.map(({ path }) => ({ path, hdu: 0 })),
    of,
  );
  return arrays.map((array) => array && values[given.indexOf(array)]);
}

export function MapsView(props: ViewProps) {
  const { models, marks, onMarks, field } = props;
  const maps = models[0].items.filter((item) => item.model.shape[2] === 1);
  // (the items of each model, by their names)
  const itemsOf = models.map((model) => new Map(model.items.map((item) => [item.item, item])));
  const arrays = maps.flatMap((item) => [
    item.data,
    item.error,
    ...itemsOf.flatMap((items) => [
      items.get(item.item)?.model,
      items.get(item.item)?.residual,
      items.get(item.item)?.difference,
    ]),
  ]);
  const values = useArrays(arrays, picturedOf(models));
  const of = (array: ObservedArray | undefined) => array && values[arrays.indexOf(array)];
  const kinds = partsWhereLit(
    models,
    'moment0',
    maps.map((item) => ({
      key: item.item,
      title: MAP_TITLES[item.item] ?? item.item,
      unit: unitText(item.model.unit),
      velocity: item.item === 'moment1',
      data: of(item.data),
      error: of(item.error),
      models: itemsOf.map((items) => {
        const own = items.get(item.item);
        return {
          model: of(own?.model),
          residual: of(own?.residual),
          difference: of(own?.difference),
        };
      }),
    })),
  );
  const [hover, setHover] = useState<Hover>(null);
  const { frame, zoom } = field;
  const { shape } = maps[0].model;
  const sky = onSky(models[0].observed, frame);
  // (the cut: as dragged, or at first along the major axis of the model
  // that the maps are about, through its centre)
  const placement = subjectOf(models).observed.placement;
  const across =
    marks.across ??
    cutThrough(shape, frame, pixelAt(frame, placement?.centre), placement?.posa ?? null, 0.45);
  return (
    <>
      <BoardBar field={field} />
      <BoardBody rolls caption={captionOf(models, props.several, false, false)}>
        {(room) => (
          <>
            {kinds.map((kind, i) => (
              <MapBlock
                key={kind.key}
                {...props}
                kind={kind}
                item={maps[i]}
                room={room}
                sky={i === 0 ? sky : null}
                hover={hover}
                onHover={setHover}
                lines={<CutLine line={across} ny={shape[1]} />}
              >
                <CutEnds
                  shape={[shape[1], shape[0]]}
                  shown={zoom.shown}
                  line={across}
                  onChange={(line) => onMarks({ across: line })}
                />
              </MapBlock>
            ))}
            <AlongCut kinds={kinds} models={models} shape={shape} frame={frame} line={across} />
          </>
        )}
      </BoardBody>
    </>
  );
}

// The maps along their cut: every pixel (the nearest) from its first end
// to its second, the data ± their errors as dots and each model as a line
// in its colour, of the map chosen (the velocity, if any)
function AlongCut({
  kinds,
  models,
  shape: [nx, ny],
  frame,
  line,
}: {
  kinds: MapKind[];
  models: BoardModel[];
  shape: number[];
  frame: SkyFrame | null;
  line: Line;
}) {
  const [chosen, setChosen] = useState<string | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const kind =
    kinds.find((each) => each.key === chosen) ?? kinds.find((each) => each.velocity) ?? kinds[0];
  const points = alongCut([nx, ny], line);
  const step = skyAlong(directionOf(angleOf(line, null), null), frame);
  const along = (values: Float32Array | undefined) =>
    points.map(({ x, y }) =>
      values && Number.isFinite(values[y * nx + x]) ? values[y * nx + x] : null,
    );
  const data = kind.data ? along(kind.data) : null;
  const error = kind.error ? along(kind.error) : null;
  const lines = linesOf(models, (m) => along(kind.models[m]?.model));
  const at = hover === null ? undefined : points[hover];
  return (
    <section>
      <BlockHead title="Along the cut">
        {kinds.length > 1 && (
          <Segments
            label="The map along the cut"
            value={kind.key}
            onChange={setChosen}
            options={kinds.map(({ key, title }) => ({ value: key, label: title }))}
          />
        )}
      </BlockHead>
      <figure className="board-figure" style={{ height: ALONG }}>
        <FigureTitle title={kind.title} about={kind.unit} />
        <div className="board-plot">
          <ProfilePlot
            x={points.map(({ t }) => t * step)}
            unit={frame ? '″' : 'px'}
            data={data}
            error={error}
            dots
            lines={lines}
            onHover={setHover}
            label={`${kind.title} along the cut`}
          />
        </div>
      </figure>
      {hover !== null && at && (
        <BoardReadout
          place={[
            `${short(at.t * step)}${frame ? '″' : ' px'} along the cut`,
            placeText(frame, [at.x, at.y]),
          ]}
          data={data ? (data[hover] ?? NaN) : undefined}
          error={error?.[hover] ?? undefined}
          models={models.map((model, m) => ({ model, value: lines[m].values[hover] ?? undefined }))}
          unit={kind.unit}
        />
      )}
    </section>
  );
}
