// Cuts through the cube of an observation. They are along the major and the minor axis of the
// model, or one is drawn by hand over the maps of the light, by its ends or its angle.
import { useState } from 'react';
import { pixelsOf } from '@/entities/evaluation/items';
import { directionOf, skyAlong } from '@/shared/lib/sky';
import { angleOf, cutThrough, middleOf, turned, type CutLine } from '@/shared/map/cut';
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
import { useCuts, useMomentMaps, type CutSlit } from '../reads';
import { modeOf } from '../residuals';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { CutGroups, type ShownCut } from './CutGroups';
import { MapGroup, type MapHover } from './MapGroup';

// At first, the ends of a drawn cut are this fraction of the map from its middle
const REACH = 1 / 3;

export function CutsView(props: ViewProps) {
  const { models, several, state, onState, marks, onMarks, field } = props;
  const { frame } = field;
  const cubes = models.map(cubeOf);
  const [first] = cubes;
  const shape = pixelsOf(first);
  const hasErrors = first.kinds.includes('error');

  const subject = subjectOf(models);
  const { placement } = subject.evaluated;
  const centre = centreOf(subject, frame);
  const pa = placement?.position_angle ?? null;
  const isOff = placement?.is_in_field === false;
  const axes = centre !== null && pa !== null && !isOff ? { centre, pa } : null;
  // If the model has no axes on the field, the cut is drawn by hand
  const how = axes ? marks.cut : 'drawn';
  const drawn = marks.drawn ?? cutThrough(shape, frame, centre, pa, REACH);
  const draw = (line: CutLine) => onMarks({ drawn: line });

  const cuts: (ShownCut & CutSlit)[] =
    how === 'axes' && axes
      ? [
          { key: 'major', title: 'Major axis', angle: axes.pa, isMajor: true },
          { key: 'minor', title: 'Minor axis', angle: axes.pa + 90 },
        ].map(({ angle, ...cut }) => ({
          ...cut,
          about: `at ${angleText(angle)}`,
          hint: ringsText(placement?.position_angle_range, several ? subject.name : 'the model'),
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
              <CutGroups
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
function slitAlong(line: CutLine, frame: ViewProps['field']['frame']) {
  const pa = angleOf(line, null);
  return { pa, step: frame && skyAlong(directionOf(pa, null), frame) };
}

const lengthOf = ([[x0, y0], [x1, y1]]: CutLine) => Math.hypot(x1 - x0, y1 - y0);

function angleText(angle: number): string {
  return `${Math.round((((angle % 360) + 360) % 360) * 10) / 10}°`;
}

function ringsText(rings: number[] | null | undefined, of: string): string | undefined {
  return rings
    ? `Of ${of}: the middle of its rings, ${angleText(rings[0])} to ${angleText(rings[1])}`
    : undefined;
}

// The maps of the light. The cut is drawn over them.
function LightMaps({
  line,
  onLine,
  ...props
}: ViewProps & {
  room: Room;
  line: CutLine;
  onLine: (line: CutLine) => void;
}) {
  const { kinds, failed } = useMomentMaps(props.models, props.marks.line);
  const [hover, setHover] = useState<MapHover>(null);
  if (failed) return <Failure>{failed}</Failure>;
  return (
    <MapGroup
      {...props}
      kind={kinds[0]}
      hasSky
      hover={hover}
      onHover={setHover}
      cut={line}
      onCut={onLine}
    />
  );
}
