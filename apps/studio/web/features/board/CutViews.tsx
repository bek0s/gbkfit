// The views of cuts of a board (see Board), offset across and velocity up:
// through the cube of an observation (PV), along the major and the minor
// axis of the model, or as drawn over the maps of the light, by its ends or
// its angle; and of the spectra of a slit, the one cut that they are. Of
// each cut, a block: its name, and under it the data, the models and their
// residuals, side by side; the rotation of the models over the data of the
// major axis; one bar of the colours for all.
import { useState, type ReactNode } from 'react';
import { usePVs, type PVDiagram } from '@/shared/api/queries';
import { short } from '@/shared/lib/format';
import { edgesOf } from '@/shared/lib/series';
import { directionOf, skyAlong } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { ColourBar } from '@/shared/map/ColourBar';
import { CUT_FOOT, CutAxes } from '@/shared/map/CutAxes';
import { CutEnds, CutLine } from '@/shared/map/CutLine';
import { MapFigure, type Contour } from '@/shared/map/MapFigure';
import { angleOf, cutThrough, middleOf, turned, type Line, type Pixel } from '@/shared/map/cut';
import { Button } from '@/shared/ui/button/Button';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Segments } from '@/shared/ui/field/Segments';
import { Failure } from '@/shared/ui/state/Note';
import { ToolGroup, ToolValue } from '@/shared/ui/view/ToolBar';
import { BAR, GAP, OVER, type Room } from './layout';
import { MapBlock, useArrays, useMomentKinds } from './MapViews';
import {
  contoursOf,
  cubeOf,
  picturedOf,
  pixelAt,
  residualOf,
  residualRange,
  subjectOf,
  type BoardModel,
  type ItemArrays,
  type ResidualMode,
} from './model';
import {
  BlockHead,
  BoardBar,
  BoardBody,
  BoardReadout,
  captionOf,
  ContoursTool,
  HEAD,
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
  type ViewProps,
} from './parts';

// The least height of a cut (px)
const LEAST = 150;

// A cut as shown: its key, its title and what is said of it, the size of a
// step of a pixel along it on the sky (arcsec; none: not known), and
// whether the rotation of the models goes over it (along the major axis)
interface ShownCut {
  key: string;
  title: string;
  about?: string;
  hint?: string;
  step: number | null;
  rotation: boolean;
}

// A cut through a cube: the slit (through a pixel, at an angle on the
// pixels, see angleOf), and how far along it it reaches either way
// (pixels; none: to the edges of the cube)
interface Cut extends ShownCut {
  pa: number;
  centre: Pixel;
  half: number | null;
}

// The diagrams of a cut: of the data and their errors, and of each model,
// its model and its residuals as shown
interface CutArrays {
  data?: PVDiagram;
  error?: PVDiagram;
  models: { model?: PVDiagram; residual?: PVDiagram }[];
}

// ---------------------------------------------------------------------------
// PV

export function PVView(props: ViewProps) {
  const { models, several, state, onState, marks, onMarks, field } = props;
  const { frame, zoom } = field;
  const cubes = models.map(({ items }) => cubeOf(items));
  const [first] = cubes;
  const { shape } = first.model;
  const subject = subjectOf(models);
  const { placement } = subject.observed;
  const centre = pixelAt(frame, placement?.centre);
  const pa = placement?.posa ?? null;
  const rings = placement?.posa_range;
  const isOff = placement?.in_field === false;
  const axes = centre !== null && pa !== null && !isOff ? { centre, pa } : null;
  // (without its axes on the field, the cut is drawn)
  const how = axes ? marks.cut : 'drawn';
  const drawn = marks.drawn ?? cutThrough(shape, frame, centre, pa, 1 / 3);
  const setDrawn = (line: Line) => onMarks({ drawn: line });
  const along = (line: Line) => ({
    pa: angleOf(line, null),
    step: frame && skyAlong(directionOf(angleOf(line, null), null), frame),
  });
  const axisCut = (key: string, title: string, angle: number): Cut => ({
    key,
    title,
    about: `at ${angleText(angle)}`,
    hint: rings
      ? `Of ${several ? subject.name : 'the model'}: the middle of its rings, ${angleText(rings[0])} to ${angleText(rings[1])}`
      : undefined,
    ...along([[0, 0], directionOf(angle, frame)]),
    centre: axes!.centre,
    half: null,
    rotation: key === 'major',
  });
  const cuts: Cut[] =
    how === 'axes'
      ? [axisCut('major', 'Major axis', axes!.pa), axisCut('minor', 'Minor axis', axes!.pa + 90)]
      : [
          {
            key: 'drawn',
            title: 'Drawn cut',
            ...along(drawn),
            centre: middleOf(drawn),
            half: Math.hypot(drawn[1][0] - drawn[0][0], drawn[1][1] - drawn[0][1]) / 2,
            rotation: false,
          },
        ];
  const mode = shownMode(first, state.mode);
  const { arrays, failed } = useCuts(first, cubes, cuts, mode, picturedOf(models, mode));
  return (
    <>
      <BoardBar field={how === 'drawn' ? field : undefined}>
        <ContoursTool state={state} onState={onState} errors={first.error !== undefined} />
        <Segments
          label="The cuts"
          value={how}
          onChange={(cut) => onMarks({ cut })}
          options={[
            {
              value: 'axes',
              label: 'Axes',
              disabled: !axes,
              title: isOff
                ? 'The centre of the model is out of the field'
                : axes
                  ? undefined
                  : 'The model has no centre and position angle',
            },
            { value: 'drawn', label: 'Drawn cut' },
          ]}
        />
        {how === 'drawn' && (
          <>
            <ToolValue>
              Angle
              <NumberInput
                value={Math.round(angleOf(drawn, frame) * 10) / 10}
                label="The position angle of the cut (degrees)"
                settled
                onChange={(angle) => setDrawn(turned(shape, frame, drawn, angle))}
              />
              °
            </ToolValue>
            {axes && (
              <ToolGroup>
                <Button
                  kind="framed"
                  onClick={() => setDrawn(cutThrough(shape, frame, axes.centre, axes.pa, 1 / 3))}
                >
                  Major axis
                </Button>
                <Button
                  kind="framed"
                  onClick={() =>
                    setDrawn(cutThrough(shape, frame, axes.centre, axes.pa + 90, 1 / 3))
                  }
                >
                  Minor axis
                </Button>
              </ToolGroup>
            )}
          </>
        )}
      </BoardBar>
      <BoardBody
        rolls
        caption={captionOf(models, several, state.contours, first.error !== undefined)}
      >
        {(room) => (
          <>
            {how === 'drawn' && (
              <LightMaps {...props} room={room} line={drawn} zoom={zoom} onLine={setDrawn} />
            )}
            {failed ? (
              <Failure>{failed}</Failure>
            ) : (
              <CutBlocks
                {...props}
                items={cubes}
                cuts={cuts}
                arrays={arrays}
                mode={mode}
                room={room}
                under={how === 'drawn'}
              />
            )}
          </>
        )}
      </BoardBody>
    </>
  );
}

// The maps of the light that a cut is drawn over
function LightMaps({
  line,
  zoom,
  onLine,
  ...props
}: ViewProps & {
  room: Room;
  line: Line;
  zoom: ViewProps['field']['zoom'];
  onLine: (line: Line) => void;
}) {
  const { item, kinds, failed } = useMomentKinds(props.models, props.marks.line);
  const [hover, setHover] = useState<{ block: string; at: Pixel } | null>(null);
  const [nx, ny] = item.model.shape;
  if (failed) return <Failure>{failed}</Failure>;
  return (
    <MapBlock
      {...props}
      kind={kinds[0]}
      item={item}
      sky={onSky(props.models[0].observed, props.field.frame)}
      hover={hover}
      onHover={setHover}
      lines={<CutLine line={line} ny={ny} />}
    >
      <CutEnds shape={[ny, nx]} shown={zoom.shown} line={line} onChange={onLine} />
    </MapBlock>
  );
}

function angleText(angle: number): string {
  return `${Math.round((((angle % 360) + 360) % 360) * 10) / 10}°`;
}

// The cuts through the cube of an observation of a view: of the data and
// their errors (of the first model's evaluation), and of every model, each
// cropped to its reach (or to the positions on the cube: the slit reaches
// its farthest corner both ways)
function useCuts(
  first: ItemArrays,
  cubes: ItemArrays[],
  cuts: Cut[],
  mode: ResidualMode,
  of: string,
): { arrays: CutArrays[]; failed: string | null } {
  const arrays = [
    first.data,
    first.error,
    ...cubes.flatMap((cube) => [cube.model, residualOf(cube, mode)]),
  ];
  const { diagrams, error } = usePVs(
    cuts.flatMap((cut) =>
      arrays.map((array) => ({ path: array?.path, pa: cut.pa, centre: cut.centre })),
    ),
    of,
  );
  const cropsOf = (cut: Cut, [data, errors, ...rest]: typeof diagrams): CutArrays => {
    const span = cut.half !== null && rest[0] ? within(rest[0], cut.half) : onCube(rest[0]);
    const crop = (pv: PVDiagram | undefined) => (pv && span ? cropped(pv, span) : pv);
    return {
      data: crop(data),
      error: crop(errors),
      models: cubes.map((_, m) => ({ model: crop(rest[2 * m]), residual: crop(rest[2 * m + 1]) })),
    };
  };
  return {
    arrays: cuts.map((cut, c) =>
      cropsOf(cut, diagrams.slice(c * arrays.length, (c + 1) * arrays.length)),
    ),
    failed: error?.message ?? null,
  };
}

// The positions of a cut on the cube (first and last; none if none is):
// those of a value in any channel (NaN beyond the cube)
function onCube(pv: PVDiagram | undefined): [number, number] | null {
  if (!pv) return null;
  const n = pv.positions.length;
  const on = (i: number) => pv.spectral.some((_, c) => Number.isFinite(pv.values[c * n + i]));
  let [start, end] = [0, n - 1];
  while (start < n && !on(start)) start++;
  while (end > start && !on(end)) end--;
  return start < n ? [start, end] : null;
}

// The positions of a cut within a reach of its centre (first and last)
function within(pv: PVDiagram, half: number): [number, number] | null {
  const kept = pv.positions
    .map((p, i) => [p, i] as const)
    .filter(([p]) => Math.abs(p) <= half + 1e-6);
  return kept.length ? [kept[0][1], kept[kept.length - 1][1]] : null;
}

// (the cuts cropped, by what they are of and their positions: the same
// arrays as long as these are, so that their maps are drawn once)
const croppings = new WeakMap<PVDiagram, Map<string, PVDiagram>>();

// A cut of some of its positions (first to last, inclusive; see croppings)
function cropped(pv: PVDiagram, [start, end]: [number, number]): PVDiagram {
  const n = pv.positions.length;
  const width = end - start + 1;
  if (width === n || end >= n) return pv;
  const kept = croppings.get(pv) ?? new Map<string, PVDiagram>();
  croppings.set(pv, kept);
  const key = `${start}:${end}`;
  if (!kept.has(key)) {
    const values = new Float32Array(pv.spectral.length * width);
    pv.spectral.forEach((_, c) =>
      values.set(pv.values.subarray(c * n + start, c * n + end + 1), c * width),
    );
    kept.set(key, { ...pv, values, positions: pv.positions.slice(start, end + 1) });
  }
  return kept.get(key)!;
}

// ---------------------------------------------------------------------------
// A slit

export function SlitView(props: ViewProps) {
  const { models, state, onState } = props;
  const items = models.map((model) => model.items[0]);
  const [first] = items;
  const [positions, channels] = first.model.shape;
  const velocities = models[0].observed.velocities ?? null;
  const mode = shownMode(first, state.mode);
  const read = useArrays(
    [first.data, first.error, ...items.flatMap((item) => [item.model, residualOf(item, mode)])],
    picturedOf(models, mode),
  );
  const [data, error, ...rest] = read.map(
    (values): PVDiagram | undefined =>
      values && {
        values,
        positions: Array.from({ length: positions }, (_, i) => i - first.model.rpix[0]),
        spectral: velocities ?? Array.from({ length: channels }, (_, c) => c),
        unit: velocities && 'km/s',
        step: first.model.step[0],
      },
  );
  return (
    <>
      <BoardBar>
        <ContoursTool state={state} onState={onState} errors={first.error !== undefined} />
      </BoardBar>
      <BoardBody
        rolls
        caption={captionOf(models, props.several, state.contours, first.error !== undefined)}
      >
        {(room) => (
          <CutBlocks
            {...props}
            items={items}
            cuts={[
              { key: 'slit', title: 'Along the slit', step: first.model.step[0], rotation: false },
            ]}
            arrays={[
              {
                data,
                error,
                models: items.map((_, m) => ({ model: rest[2 * m], residual: rest[2 * m + 1] })),
              },
            ]}
            mode={mode}
            room={room}
          />
        )}
      </BoardBody>
    </>
  );
}

// ---------------------------------------------------------------------------
// The blocks of cuts

// Cuts, a block each, as tall as their room lets them all be seen (under:
// they are under other pictures), their colour bars under the last
function CutBlocks({
  models,
  several,
  state,
  onState,
  items,
  cuts,
  arrays,
  mode,
  room,
  under = false,
}: ViewProps & {
  items: ItemArrays[];
  cuts: ShownCut[];
  arrays: CutArrays[];
  mode: ResidualMode;
  room: Room;
  under?: boolean;
}) {
  const [first] = items;
  const colours = useBoardColours('cuts');
  const [hover, setHover] = useState<{ cut: number; at: Pixel } | null>(null);
  const slots = slotsOf(models, {
    data: first.data !== undefined,
    residual: (m) => residualOf(items[m], mode) !== undefined,
  });
  const { side, layout } = layoutIn(room, slots, several, true);
  const rows = new Set(layout.places.map(({ row }) => row)).size * cuts.length;
  const over = OVER + CUT_FOOT;
  // (under others, as much of the room as they leave)
  const left =
    room.height -
    (under ? HEAD + OVER + side + BAR + GAP : 0) -
    cuts.length * HEAD -
    rows * over -
    (rows - 1) * GAP -
    BAR;
  const height = Math.floor(Math.min(side, Math.max(LEAST, left / rows)));
  const base = first.data ? arrays[0]?.data : arrays[0]?.models[0]?.model;
  const range = base ? pvRange(base) : null;
  const unit = unitText(first.model.unit);
  // (the peak of each model, of all of the cuts)
  const peaks = models.map((_, m) =>
    state.contours
      ? Math.max(
          0,
          ...arrays.map(({ models: each }) => (each[m]?.model ? pvRange(each[m].model)[1] : 0)),
        )
      : 0,
  );
  const subject = subjectOf(models);
  const turning = (subject.part ? [subject] : models).filter(({ observed }) => observed.rotation);
  const hovered = hover && arrays[hover.cut];
  const at = (pv: PVDiagram | undefined) =>
    pv && hover ? pv.values[hover.at[1] * pv.positions.length + hover.at[0]] : undefined;
  return (
    <>
      {cuts.map((cut, c) => {
        const { data, error, models: diagrams } = arrays[c];
        const diagramOf = ({ kind, model }: { kind: string; model: number }) =>
          kind === 'data'
            ? data
            : kind === 'model'
              ? diagrams[model]?.model
              : diagrams[model]?.residual;
        const contours: Contour[] = state.contours
          ? models.map(({ key, colour }, m) => ({
              key,
              colour,
              d: contoursOf(
                diagrams[m]?.model?.values,
                error?.values,
                shapeOf(diagrams[m]?.model),
                peaks[m],
              ),
            }))
          : [];
        const isLast = c === cuts.length - 1;
        return (
          <section key={cut.key}>
            <BlockHead title={cut.title} about={cut.about} hint={cut.hint}>
              {cut.rotation && cut.step && turning.length > 0 && <RotationKey models={turning} />}
            </BlockHead>
            <Pictures
              layout={layout}
              side={side}
              slots={slots}
              picture={(slot, isFirst) => {
                const pv = diagramOf(slot);
                const isLeft = layout.places[slots.indexOf(slot)].column === 1;
                return (
                  <MapFigure
                    title={slotName(slot, models, several)}
                    about={slotAbout(slot, models, several, mode, pv?.values)}
                    values={pv?.values}
                    shape={shapeOf(pv)}
                    range={slot.kind === 'residual' ? residualRange(mode, range) : range}
                    diverging={slot.kind === 'residual'}
                    size={[side, height]}
                    contours={contours}
                    {...(slot.kind === 'residual' ? colours.residual : colours.values)}
                    cursor={hover?.cut === c ? hover.at : null}
                    onCursor={(pixel) => setHover(pixel && { cut: c, at: pixel })}
                    label={`${slotLabel(slot, models)}, ${cut.title.toLowerCase()}`}
                    lines={
                      isFirst && cut.rotation && cut.step && pv
                        ? turning.map(({ key, colour, observed }) => (
                            <RotationDots
                              key={key}
                              pv={pv}
                              rotation={observed.rotation!}
                              step={cut.step!}
                              colour={colour}
                            />
                          ))
                        : undefined
                    }
                    axes={
                      pv && (
                        <CutAxes
                          size={[side, height]}
                          across={edgesOf(pv.positions, cut.step ?? 1)}
                          up={isLeft ? edgesOf(pv.spectral) : null}
                          unit={cut.step ? '″' : ' px'}
                          upUnit={pv.unit ?? 'channel'}
                        />
                      )
                    }
                  />
                );
              }}
              bar={isLast && <ColourBar range={range} unit={unit} {...colours.values} />}
              residualBar={
                isLast && (
                  <ResidualBar
                    item={first}
                    mode={mode}
                    onMode={(next) => onState({ mode: next })}
                    data={range}
                    unit={unit}
                    colours={colours.residual}
                  />
                )
              }
            />
          </section>
        );
      })}
      {hover && hovered && (hovered.data ?? hovered.models[0]?.model) && (
        <BoardReadout
          place={placeOf(cuts[hover.cut], (hovered.data ?? hovered.models[0].model)!, hover.at)}
          data={first.data && (at(hovered.data) ?? NaN)}
          error={at(hovered.error)}
          models={models.map((model, m) => ({
            model,
            value: at(hovered.models[m]?.model),
            sigma: mode === 'sigma' ? at(hovered.models[m]?.residual) : undefined,
          }))}
          unit={unit}
        />
      )}
    </>
  );
}

const shapeOf = (pv: PVDiagram | undefined): [number, number] =>
  pv ? [pv.spectral.length, pv.positions.length] : [1, 1];

// Where a point of a cut is, as the readout says it
function placeOf({ title, step }: ShownCut, pv: PVDiagram, [x, y]: Pixel): string[] {
  return [
    title,
    step ? `${short(pv.positions[x] * step)}″` : `${short(pv.positions[x])} px`,
    pv.unit ? `${short(pv.spectral[y])} ${pv.unit}` : `channel ${y}`,
  ];
}

// The range of the colours of a cut: from its median (of the noise) to
// its brightest, as of a cube (see the server's cube_range), kept with it
const pvRanges = new WeakMap<PVDiagram, [number, number]>();

function pvRange(pv: PVDiagram): [number, number] {
  const kept = pvRanges.get(pv);
  if (kept) return kept;
  const sorted = pv.values.filter(Number.isFinite).sort();
  const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))];
  const range: [number, number] =
    sorted.length === 0
      ? [0, 1]
      : at(0.999) > at(0.5)
        ? [at(0.5), at(0.999)]
        : [at(0.5), at(0.5) + 1];
  pvRanges.set(pv, range);
  return range;
}

// What the dots over a cut are: the rotation of each model, in its colour
// (its name is over its own picture)
function RotationKey({ models }: { models: BoardModel[] }) {
  return (
    <span
      className="board-key"
      title="The rotation of the model along its major axis, projected on the line of sight"
    >
      {models.map(({ key, name, colour }) => (
        <i
          key={key}
          className="board-dot"
          style={{ background: colour }}
          title={models.length > 1 ? `Rotation of ${name}` : undefined}
        />
      ))}
      rotation
    </span>
  );
}

// The rotation of a model along its major axis, projected on the line of
// sight (see the server's Rotation), as dots over a cut along that axis,
// in its colour: at its positions (arcsec, over the size of a pixel, step)
// and velocities, in the pixels of the cut (those on it)
function RotationDots({
  pv,
  rotation,
  step,
  colour,
}: {
  pv: PVDiagram;
  rotation: { positions: number[]; velocities: number[] };
  step: number;
  colour: string;
}): ReactNode {
  const [npositions, nchannels] = [pv.positions.length, pv.spectral.length];
  if (npositions < 2 || nchannels < 2) return null;
  const [p0, dp] = [pv.positions[0], pv.positions[1] - pv.positions[0]];
  const [v0, dv] = [pv.spectral[0], pv.spectral[1] - pv.spectral[0]];
  const points = rotation.positions
    .map(
      (position, i) => [(position / step - p0) / dp, (rotation.velocities[i] - v0) / dv] as const,
    )
    .filter(
      ([column, channel]) =>
        column >= 0 && column <= npositions - 1 && channel >= 0 && channel <= nchannels - 1,
    );
  // (each a round dot of a size on the screen: a line of no length, its
  // ends round, as wide as the dot)
  const d = points
    .map(
      ([column, channel]) =>
        `M${(column + 0.5).toFixed(2)} ${(nchannels - channel - 0.5).toFixed(2)}h0`,
    )
    .join('');
  return (
    <g className="board-dots">
      <path className="board-halo" d={d} />
      <path d={d} style={{ stroke: colour }} />
    </g>
  );
}
