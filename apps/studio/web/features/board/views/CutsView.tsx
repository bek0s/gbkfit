// Cuts through the cube of an observation: along the major and the minor axis
// of the model, or one drawn over the maps of the light, by its ends or its
// angle.
import { useState } from 'react';
import { directionOf, skyAlong } from '@/shared/lib/sky';
import { CutEnds, CutLine } from '@/shared/map/CutLine';
import { angleOf, cutThrough, middleOf, turned, type Line } from '@/shared/map/cut';
import { Button } from '@/shared/ui/button/Button';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Segments } from '@/shared/ui/field/Segments';
import { Failure } from '@/shared/ui/state/Note';
import { ToolGroup, ToolValue } from '@/shared/ui/view/ToolBar';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { ContoursTool } from '../ContoursTool';
import type { Room } from '../layout';
import { centreOf, cubeOf, subjectOf } from '../models';
import { useCuts, useMomentMaps, type Slit } from '../reads';
import { modeOf } from '../residuals';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { CutBlocks, type ShownCut } from './CutBlocks';
import { MapBlock, type MapHover } from './MapBlock';

// How far the ends of a cut are from its middle at first, of the map
const REACH = 1 / 3;

export function CutsView(props: ViewProps) {
  const { models, several, state, onState, marks, onMarks, field } = props;
  const { frame } = field;
  const cubes = models.map(({ items }) => cubeOf(items));
  const [first] = cubes;
  const { shape } = first.model;
  const hasErrors = first.error !== undefined;

  const subject = subjectOf(models);
  const { placement } = subject.observed;
  const centre = centreOf(subject, frame);
  const pa = placement?.posa ?? null;
  const isOff = placement?.in_field === false;
  const axes = centre !== null && pa !== null && !isOff ? { centre, pa } : null;
  // (without its axes on the field, the cut is drawn)
  const how = axes ? marks.cut : 'drawn';
  const drawn = marks.drawn ?? cutThrough(shape, frame, centre, pa, REACH);
  const draw = (line: Line) => onMarks({ drawn: line });

  const cuts: (ShownCut & Slit)[] =
    how === 'axes' && axes
      ? [
          { key: 'major', title: 'Major axis', angle: axes.pa, isMajor: true },
          { key: 'minor', title: 'Minor axis', angle: axes.pa + 90 },
        ].map(({ angle, ...cut }) => ({
          ...cut,
          about: `at ${angleText(angle)}`,
          hint: ringsText(placement?.posa_range, several ? subject.name : 'the model'),
          ...slitAlong([[0, 0], directionOf(angle, frame)], frame),
          centre: axes.centre,
          reach: null,
        }))
      : [
          {
            key: 'drawn',
            title: 'Drawn cut',
            ...slitAlong(drawn, frame),
            centre: middleOf(drawn),
            reach: lengthOf(drawn) / 2,
          },
        ];
  const mode = modeOf(first, state.mode);
  const { diagrams, failed } = useCuts(models, cuts, mode);
  return (
    <>
      <BoardBar field={how === 'drawn' ? field : undefined}>
        <ContoursTool state={state} onState={onState} hasErrors={hasErrors} />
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
          <ToolValue>
            Angle
            <NumberInput
              value={Math.round(angleOf(drawn, frame) * 10) / 10}
              label="The position angle of the cut (degrees)"
              settled
              onChange={(angle) => draw(turned(shape, frame, drawn, angle))}
            />
            °
          </ToolValue>
        )}
        {how === 'drawn' && axes && (
          <ToolGroup>
            {[
              { name: 'Major axis', angle: axes.pa },
              { name: 'Minor axis', angle: axes.pa + 90 },
            ].map(({ name, angle }) => (
              <Button
                key={name}
                kind="framed"
                onClick={() => draw(cutThrough(shape, frame, axes.centre, angle, REACH))}
              >
                {name}
              </Button>
            ))}
          </ToolGroup>
        )}
      </BoardBar>
      <BoardBody rolls caption={captionOf(models, several, state.contours ? { hasErrors } : null)}>
        {(room) => (
          <>
            {how === 'drawn' && <LightMaps {...props} room={room} line={drawn} onLine={draw} />}
            {failed ? (
              <Failure>{failed}</Failure>
            ) : (
              <CutBlocks
                {...props}
                items={cubes}
                cuts={cuts}
                diagrams={diagrams}
                mode={mode}
                room={room}
                isUnderMaps={how === 'drawn'}
              />
            )}
          </>
        )}
      </BoardBody>
    </>
  );
}

// The angle of a slit on the pixels, and the size on the sky of a step along it
function slitAlong(line: Line, frame: ViewProps['field']['frame']) {
  const pa = angleOf(line, null);
  return { pa, step: frame && skyAlong(directionOf(pa, null), frame) };
}

const lengthOf = ([[x0, y0], [x1, y1]]: Line) => Math.hypot(x1 - x0, y1 - y0);

function angleText(angle: number): string {
  return `${Math.round((((angle % 360) + 360) % 360) * 10) / 10}°`;
}

function ringsText(rings: number[] | null | undefined, of: string): string | undefined {
  return rings
    ? `Of ${of}: the middle of its rings, ${angleText(rings[0])} to ${angleText(rings[1])}`
    : undefined;
}

// The maps of the light, over which a cut is drawn
function LightMaps({
  line,
  onLine,
  ...props
}: ViewProps & {
  room: Room;
  line: Line;
  onLine: (line: Line) => void;
}) {
  const { kinds, failed } = useMomentMaps(props.models, props.marks.line);
  const [hover, setHover] = useState<MapHover>(null);
  const [light] = kinds;
  const [nx, ny] = light.item.model.shape;
  if (failed) return <Failure>{failed}</Failure>;
  return (
    <MapBlock
      {...props}
      kind={light}
      hasSky
      hover={hover}
      onHover={setHover}
      lines={<CutLine line={line} ny={ny} />}
    >
      <CutEnds shape={[ny, nx]} shown={props.field.zoom.shown} line={line} onChange={onLine} />
    </MapBlock>
  );
}
