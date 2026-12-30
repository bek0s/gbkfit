// The cube of an observation: a channel of the data, of each model and of its residuals, side by
// side. The stepper of the bar, the arrow keys and the line on the spectrum change the channel.
//
// Under the maps is the spectrum of the galaxy. A click on a map shows that of the pixel instead. A
// second click on the pixel, Esc or a button go back to that of the galaxy.
import { useState } from 'react';
import { channelsOf, pixelsOf } from '@/entities/evaluation/items';
import { nearestIndex } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { MapFigure } from '@/shared/map/MapFigure';
import { Contour, Crosshair, Marks, PixelMark } from '@/shared/map/Marks';
import { type Pixel } from '@/shared/map/pixels';
import { useEscape, useStepKeys } from '@/shared/ui/hooks/keys';
import { Stepper } from '@/shared/ui/view/ToolBar';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { useBoardColours } from '../colours';
import { PictureGrid } from '../PictureGrid';
import { contoursOf } from '../contours';
import { ContoursTool } from '../ContoursTool';
import { layoutIn, spectrumHeight } from '../layout';
import { channelTextOf, cubeOf, pixelPlaceText, subjectOf, type BoardModel } from '../models';
import { useCubeChannel, useCubeSpectra } from '../reads';
import { Readout } from '../Readout';
import { hasResidual, modeOf } from '../residuals';
import { captionOf, slotsOf } from '../slots';
import type { ViewProps } from '../state';
import { CubeSpectra } from './CubeSpectra';
import { FieldSky } from './FieldSky';

// The channel that is shown at first: the one at the middle of the light of the data. Without data,
// it is the one at the systemic velocity of the galaxy, or, if that is not known, the middle one of
// the cube.
function firstChannel(models: BoardModel[], nchannels: number): number {
  const { central_channel: middle, spectral_axis: axis } = models[0].evaluated;
  const landed = subjectOf(models).evaluated.placement?.systemic_velocity ?? null;
  return (
    middle ??
    (axis && landed !== null ? nearestIndex(axis.values, landed) : null) ??
    Math.floor(nchannels / 2)
  );
}

export function CubeView({ models, several, state, onState, marks, onMarks, field }: ViewProps) {
  const first = cubeOf(models[0]);
  const hasData = first.kinds.includes('data');
  const hasErrors = first.kinds.includes('error');
  const [nx, ny] = pixelsOf(first);
  const nchannels = channelsOf(first);
  const unit = unitText(first.unit);

  const channel = Math.min(nchannels - 1, marks.channel ?? firstChannel(models, nchannels));
  const setChannel = (next: number) =>
    onMarks({ channel: Math.min(nchannels - 1, Math.max(0, next)) });
  useStepKeys((by) => setChannel(channel + by));
  const channelText = channelTextOf(models[0], channel);

  // A pixel that is not on the grid, e.g. of data that were cropped since, counts as not picked
  const pixel = marks.pixel && marks.pixel[0] < nx && marks.pixel[1] < ny ? marks.pixel : null;
  const pick = (next: Pixel | null) => onMarks({ pixel: next });
  useEscape(pixel ? () => pick(null) : null);

  const mode = modeOf(first, state.mode);
  const { planes, failed } = useCubeChannel(models, channel, mode);
  const range = (hasData ? planes.data : planes.models[0].model)?.display_range ?? null;
  const contours = state.contours
    ? contoursOf(
        models,
        planes,
        () => [ny, nx],
        (plane) => plane.display_range?.[1] ?? 0,
      )
    : [];
  const spectra = useCubeSpectra(models, pixel);
  const colours = useBoardColours('cube');
  const [cursor, setCursor] = useState<Pixel | null>(null);
  const slots = slotsOf(models, {
    data: hasData,
    residual: (m) => hasResidual(cubeOf(models[m]), mode),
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
      <BoardBody
        failed={failed}
        caption={captionOf(models, several, state.contours ? { hasErrors } : null)}
      >
        {(room) => {
          const layout = layoutIn(room, slots, several);
          return (
            <PictureGrid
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
                onMode: hasResidual(first, 'sigma') ? (next) => onState({ mode: next }) : null,
              }}
              spectrum={
                <CubeSpectra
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
                    {pixel && <PixelMark at={pixel} />}
                    <Crosshair at={cursor} />
                  </Marks>
                  {isFirst && <FieldSky psf={models[0].evaluated.psf} frame={field.frame} />}
                </MapFigure>
              )}
            </PictureGrid>
          );
        }}
      </BoardBody>
      {cursor && (
        <Readout
          place={[pixelPlaceText(cursor, field.frame), channelText]}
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
