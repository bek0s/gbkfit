// The view of the cube of an observation on a board (see Board): a channel
// of the data, of each model and of its residuals, side by side, which the
// stepper of the bar, the arrow keys and the line on the spectrum change;
// and under them the spectrum of the galaxy (summed over the pixels where
// the data have signal), or of the pixel that a click on a map picks (a
// click on it again, Esc or its button take it off).
import { useEffect, useRef, useState } from 'react';
import { useChannelsOf, useProfilesOf, useSpectra } from '../../api/queries';
import { SNR } from '../../components/CubeViewer';
import { ClearIcon } from '../../components/icons';
import { PictureName } from '../../components/MapPanel';
import { IconButton } from '../../components/ui/basics';
import { Stepper } from '../../components/ui/views';
import { unitText } from '../../components/units';
import { useStepKeys } from '../../components/useStepKeys';
import { OVER, spectrumHeight } from './layout';
import {
  contoursOf,
  cubeOf,
  nearest,
  picturedOf,
  placeText,
  residualOf,
  residualRange,
  short,
  subjectOf,
  type Pixel,
} from './model';
import {
  Bar,
  BoardBar,
  BoardBody,
  BoardMap,
  BoardReadout,
  captionOf,
  ContoursTool,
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
  type Contour,
  type ViewProps,
} from './parts';
import { linesOf, ProfilePlot } from './ProfilePlot';

export function CubeView({ models, several, state, onState, marks, onMarks, field }: ViewProps) {
  const cubes = models.map(({ items }) => cubeOf(items));
  const [first] = cubes;
  const { observed } = models[0];
  const [nx, ny, nchannels] = first.model.shape;
  const shape: [number, number] = [ny, nx];
  const velocities = observed.velocities ?? null;
  // (one off the grid, e.g. of data since cropped, is not picked)
  const pixel =
    marks.pixel && marks.pixel[0] < shape[1] && marks.pixel[1] < shape[0] ? marks.pixel : null;
  // (at first, the middle of the light of the data; without data, where
  // the lines of the galaxy land, or the middle of the cube)
  const middle =
    observed.middle ??
    nearest(velocities, subjectOf(models).observed.placement?.velocity ?? null) ??
    Math.floor(nchannels / 2);
  const channel = Math.min(nchannels - 1, marks.channel ?? middle);
  const setChannel = (next: number) =>
    onMarks({ channel: Math.min(nchannels - 1, Math.max(0, next)) });
  useStepKeys((by) => setChannel(channel + by));
  const setPixel = (next: Pixel | null) => onMarks({ pixel: next });
  useEscape(pixel ? () => setPixel(null) : null);
  const mode = shownMode(first, state.mode);
  const [data, error, ...planes] = useChannelsOf(
    [
      first.data?.path ?? null,
      first.error?.path ?? null,
      ...cubes.map((cube) => cube.model.path),
      ...cubes.map((cube) => residualOf(cube, mode)?.path ?? null),
    ],
    0,
    [channel],
    picturedOf(models, mode),
  ).map(([plane]) => plane);
  const modelPlanes = planes.slice(0, cubes.length);
  const residualPlanes = planes.slice(cubes.length);
  const valuesOf = (kind: 'data' | 'model' | 'residual', model: number) =>
    (kind === 'data' ? data : kind === 'model' ? modelPlanes[model] : residualPlanes[model])?.plane
      .values;
  const range = (first.data ? data : modelPlanes[0])?.range ?? null;
  const unit = unitText(first.model.unit);
  const colours = useBoardColours('cube');
  const [cursor, setCursor] = useState<Pixel | null>(null);
  const contours: Contour[] = state.contours
    ? models.map(({ key, colour }, m) => ({
        key,
        colour,
        d: contoursOf(
          modelPlanes[m]?.plane.values,
          error?.plane.values,
          shape,
          modelPlanes[m]?.range[1] ?? 0,
        ),
      }))
    : [];
  const slots = slotsOf(models, {
    data: first.data !== undefined,
    residual: (m) => residualOf(cubes[m], mode) !== undefined,
  });
  const residuals = slots.some(({ kind }) => kind === 'residual');
  const velocityText = velocities ? `${short(velocities[channel])} km/s` : `Channel ${channel}`;
  return (
    <>
      <BoardBar field={field}>
        <ContoursTool state={state} onState={onState} errors={first.error !== undefined} />
        <Stepper
          text={velocityText}
          before="The channel before (←)"
          after="The channel after (→)"
          onBefore={channel > 0 ? () => setChannel(channel - 1) : undefined}
          onAfter={channel < nchannels - 1 ? () => setChannel(channel + 1) : undefined}
        />
      </BoardBar>
      <BoardBody caption={captionOf(models, several, state.contours, first.error !== undefined)}>
        {(room) => {
          const { side, layout } = layoutIn(room, slots, several);
          return (
            <Pictures
              layout={layout}
              side={side}
              slots={slots}
              picture={(slot, isFirst) => (
                <BoardMap
                  title={slotName(slot, models, several)}
                  about={slotAbout(slot, models, several, mode, valuesOf(slot.kind, slot.model))}
                  values={valuesOf(slot.kind, slot.model)}
                  shape={shape}
                  range={slot.kind === 'residual' ? residualRange(mode, range) : range}
                  diverging={slot.kind === 'residual'}
                  size={[side, side]}
                  zoom={{ of: field.zoom, wheel: true }}
                  sky={isFirst ? onSky(observed, field.frame) : null}
                  contours={contours}
                  colours={slot.kind === 'residual' ? colours.residual : colours.values}
                  mark={pixel}
                  cursor={cursor}
                  onCursor={setCursor}
                  onPick={(at) =>
                    setPixel(pixel && at[0] === pixel[0] && at[1] === pixel[1] ? null : at)
                  }
                  label={`${slotLabel(slot, models)}, ${velocityText}`}
                />
              )}
              bar={<Bar range={range} unit={unit} colours={colours.values} />}
              residualBar={
                residuals && (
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
              spectrum={
                <Spectrum
                  models={models}
                  pixel={pixel}
                  onPixel={setPixel}
                  channel={channel}
                  onChannel={setChannel}
                  frame={field.frame}
                  height={spectrumHeight(room, side, layout)}
                />
              }
            />
          );
        }}
      </BoardBody>
      {cursor && (
        <BoardReadout
          place={[placeText(field.frame, cursor), velocityText]}
          data={first.data && (valueAt(data?.plane.values, nx, cursor) ?? NaN)}
          error={valueAt(error?.plane.values, nx, cursor)}
          models={models.map((model, m) => ({
            model,
            value: valueAt(modelPlanes[m]?.plane.values, nx, cursor),
            sigma:
              mode === 'sigma' ? valueAt(residualPlanes[m]?.plane.values, nx, cursor) : undefined,
          }))}
          unit={unit}
        />
      )}
    </>
  );
}

// The spectra of the data and the models: of a pixel, or of the galaxy,
// over the pixels where the data have signal (without data, over all of
// the field)
function Spectrum({
  models,
  pixel,
  onPixel,
  channel,
  onChannel,
  frame,
  height,
}: Pick<ViewProps, 'models'> & {
  pixel: Pixel | null;
  onPixel: (pixel: null) => void;
  channel: number;
  onChannel: (channel: number) => void;
  frame: ViewProps['field']['frame'];
  height: number;
}) {
  const cubes = models.map(({ items }) => cubeOf(items));
  const [first] = cubes;
  const paths = cubes.map((cube) => cube.model.path);
  const ofGalaxy = pixel === null && first.data !== undefined;
  const { profiles, error: noProfiles } = useProfilesOf(
    ofGalaxy ? first.data?.path : undefined,
    paths,
    first.error?.path,
    SNR,
    picturedOf(models),
  );
  const { spectra, error: noSpectra } = useSpectra(
    ofGalaxy ? [] : [first.data?.path, first.error?.path, ...paths],
    pixel,
    picturedOf(models),
  );
  const [hover, setHover] = useState<number | null>(null);
  const unit = unitText(first.model.unit);
  const velocities = models[0].observed.velocities ?? null;
  const [profile] = profiles;
  const failed = (noProfiles ?? noSpectra)?.message;
  const data = ofGalaxy ? profile?.data : spectra[0]?.values;
  const error = ofGalaxy ? profile?.error : spectra[1]?.values;
  const of = (m: number) => (ofGalaxy ? profiles[m]?.model : spectra[2 + m]?.values);
  const isRead = models.every((_, m) => of(m)) && (data || !first.data);
  const count = profile?.npixels;
  const [title, about] = pixel
    ? [
        placeText(null, pixel),
        [placeText(frame, pixel).split(' · ')[1], unit].filter(Boolean).join(', '),
      ]
    : [
        ofGalaxy ? 'Whole galaxy' : 'Whole field',
        count === 0 ? `no signal above ${SNR}σ` : ['sum', unit].filter(Boolean).join(', '),
      ];
  return (
    <figure className="board-figure" style={{ height }}>
      <PictureName
        title={title}
        about={
          <span
            title={count ? `Over the ${count} pixels where the data are above ${SNR}σ` : undefined}
          >
            {about}
          </span>
        }
      >
        {pixel && (
          <IconButton label="The whole galaxy (Esc)" onClick={() => onPixel(null)}>
            <ClearIcon />
          </IconButton>
        )}
      </PictureName>
      <div className="board-plot" style={{ height: height - OVER }}>
        {failed ? (
          <p className="error">{failed}</p>
        ) : isRead ? (
          <ProfilePlot
            x={velocities ?? Array.from({ length: first.model.shape[2] }, (_, i) => i)}
            unit={velocities ? 'km/s' : 'channel'}
            data={data ?? null}
            error={error}
            lines={linesOf(models, (m) => of(m)!)}
            channel={channel}
            onPick={onChannel}
            onHover={setHover}
            label={`The spectrum of ${pixel ? 'the pixel' : ofGalaxy ? 'the galaxy' : 'the field'}`}
          />
        ) : (
          <div className="gx-map-wait" />
        )}
      </div>
      {hover !== null && isRead && (
        <BoardReadout
          place={[velocities ? `${short(velocities[hover])} km/s` : `Channel ${hover}`]}
          data={data ? (data[hover] ?? NaN) : undefined}
          error={error?.[hover] ?? undefined}
          models={models.map((model, m) => ({ model, value: of(m)?.[hover] ?? undefined }))}
          unit={unit}
        />
      )}
    </figure>
  );
}

// What Esc does, while it does something
function useEscape(action: (() => void) | null): void {
  const latest = useRef(action);
  latest.current = action;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && latest.current?.();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}
