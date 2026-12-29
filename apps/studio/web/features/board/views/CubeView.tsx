// The cube of an observation: a channel of the data, of each model and of its
// residuals, side by side, which the stepper of the bar, the arrow keys and
// the line on the spectrum change; and under them the spectrum of the galaxy,
// or of the pixel that a click on a map picks. A click on it again, Esc or its
// button take it off.
import { useState } from 'react';
import { short } from '@/shared/lib/format';
import { nearestIndex } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { MapFigure } from '@/shared/map/MapFigure';
import { Contour, Crosshair, Marks } from '@/shared/map/Marks';
import { type Pixel } from '@/shared/map/pixels';
import { useEscape, useStepKeys } from '@/shared/ui/hooks/keys';
import { Stepper } from '@/shared/ui/view/ToolBar';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { useBoardColours } from '../colours';
import { Comparison } from '../Comparison';
import { contoursOf } from '../contours';
import { ContoursTool } from '../ContoursTool';
import { layoutIn, spectrumHeight } from '../layout';
import { cubeOf, placeText, subjectOf, type BoardModel } from '../models';
import { useCubeChannel, useCubeSpectra } from '../reads';
import { Readout } from '../Readout';
import { modeOf, residualOf } from '../residuals';
import { captionOf, slotsOf } from '../slots';
import type { ViewProps } from '../state';
import { CubeSpectrum } from './CubeSpectrum';
import { FieldSky } from './FieldSky';

// The channel shown at first: the middle of the light of the data; without
// data, where the lines of the galaxy land, or the middle of the cube
function firstChannel(models: BoardModel[], nchannels: number): number {
  const { middle, velocities } = models[0].observed;
  const landed = subjectOf(models).observed.placement?.velocity ?? null;
  return (
    middle ??
    (velocities && landed !== null ? nearestIndex(velocities, landed) : null) ??
    Math.floor(nchannels / 2)
  );
}

export function CubeView({ models, several, state, onState, marks, onMarks, field }: ViewProps) {
  const cubes = models.map(({ items }) => cubeOf(items));
  const [first] = cubes;
  const hasErrors = first.error !== undefined;
  const { observed } = models[0];
  const [nx, ny, nchannels] = first.model.shape;
  const unit = unitText(first.model.unit);

  const channel = Math.min(nchannels - 1, marks.channel ?? firstChannel(models, nchannels));
  const setChannel = (next: number) =>
    onMarks({ channel: Math.min(nchannels - 1, Math.max(0, next)) });
  useStepKeys((by) => setChannel(channel + by));
  const channelText = observed.velocities
    ? `${short(observed.velocities[channel])} km/s`
    : `Channel ${channel}`;

  // (one off the grid, e.g. of data since cropped, is not picked)
  const pixel = marks.pixel && marks.pixel[0] < nx && marks.pixel[1] < ny ? marks.pixel : null;
  const pick = (next: Pixel | null) => onMarks({ pixel: next });
  useEscape(pixel ? () => pick(null) : null);

  const mode = modeOf(first, state.mode);
  const planes = useCubeChannel(models, channel, mode);
  const range = (first.data ? planes.data : planes.models[0].model)?.range ?? null;
  const contours = state.contours
    ? contoursOf(
        models,
        planes,
        () => [ny, nx],
        (plane) => plane.range[1],
      )
    : [];
  const spectra = useCubeSpectra(models, pixel);
  const colours = useBoardColours('cube');
  const [cursor, setCursor] = useState<Pixel | null>(null);
  const slots = slotsOf(models, {
    data: first.data !== undefined,
    residual: (m) => residualOf(cubes[m], mode) !== undefined,
  });
  return (
    <>
      <BoardBar field={field}>
        <ContoursTool state={state} onState={onState} hasErrors={hasErrors} />
        <Stepper
          text={channelText}
          before="The channel before (←)"
          after="The channel after (→)"
          onBefore={channel > 0 ? () => setChannel(channel - 1) : undefined}
          onAfter={channel < nchannels - 1 ? () => setChannel(channel + 1) : undefined}
        />
      </BoardBar>
      <BoardBody caption={captionOf(models, several, state.contours ? { hasErrors } : null)}>
        {(room) => {
          const layout = layoutIn(room, slots, several);
          return (
            <Comparison
              models={models}
              several={several}
              layout={layout}
              compared={planes}
              what={channelText}
              range={range}
              unit={unit}
              colours={colours}
              residuals={{
                mode,
                onMode: first.residual ? (next) => onState({ mode: next }) : null,
              }}
              spectrum={
                <CubeSpectrum
                  models={models}
                  {...spectra}
                  pixel={pixel}
                  onWhole={() => pick(null)}
                  channel={channel}
                  onChannel={setChannel}
                  frame={field.frame}
                  height={spectrumHeight(room, layout)}
                />
              }
            >
              {(figure, _, { isFirst }) => (
                <MapFigure
                  {...figure}
                  shape={[ny, nx]}
                  size={[layout.side, layout.side]}
                  zoom={{ of: field.zoom, wheel: true }}
                  onHover={setCursor}
                  onPick={(at) => pick(pixel?.[0] === at[0] && pixel[1] === at[1] ? null : at)}
                >
                  <Marks>
                    {contours.map(({ key, ...contour }) => (
                      <Contour key={key} {...contour} />
                    ))}
                    {pixel && (
                      <rect
                        className="ob-picked"
                        x={pixel[0]}
                        y={ny - 1 - pixel[1]}
                        width={1}
                        height={1}
                      />
                    )}
                    <Crosshair at={cursor} />
                  </Marks>
                  {isFirst && <FieldSky observed={observed} frame={field.frame} />}
                </MapFigure>
              )}
            </Comparison>
          );
        }}
      </BoardBody>
      {cursor && (
        <Readout
          place={[placeText(cursor, field.frame), channelText]}
          models={models}
          compared={planes}
          at={({ values }) => values[cursor[1] * nx + cursor[0]]}
          mode={mode}
          unit={unit}
        />
      )}
    </>
  );
}
