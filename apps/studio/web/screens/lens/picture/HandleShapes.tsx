import type { ReactNode } from 'react';
import { fmt, readable } from '@/shared/lib/format';
import { directionOf } from '@/shared/lib/sky';
import { angleOf } from '@/shared/map/cut';
import type { HandleKey, Handles } from './handles';
import styles from './HandleShapes.module.css';
import { Knob } from './Knob';
import type { PlaneScale } from './Plane';

interface ShapesProps {
  handles: Handles;
  // The half-width of the field (arcsec)
  half: number;
  place: PlaneScale;
  // Sets a parameter, by its name, to the value under the pointer. The screen then rounds the
  // value.
  onHandle: (name: string, value: number) => void;
}

// The handles of the selected piece. The drag of a handle sets the parameters that it shows.
export const HandleShapes = (props: ShapesProps) =>
  props.handles.kind === 'shear' ? <ShearHandle {...props} /> : <ShapeHandles {...props} />;

const setterOf =
  ({ handles: { names }, onHandle }: ShapesProps) =>
  (key: HandleKey, value: number) => {
    const name = names[key];
    if (name !== undefined) onHandle(name, value);
  };

// The line of a shear is as long as the shear is strong. A shear of 1 would be this many
// half-widths of the field long.
const SHEAR_LENGTH = 8;

function ShearHandle(props: ShapesProps) {
  const { handles, half, place } = props;
  const set = setterOf(props);
  const { posa = 0, gamma = 0 } = handles.values;
  const [ux, uy] = directionOf(posa, null);
  const length = gamma * half * SHEAR_LENGTH;
  const end: [number, number] = [length * ux, length * uy];
  return (
    <g>
      <Line from={[-end[0], -end[1]]} to={end} place={place} />
      <Knob
        at={end}
        place={place}
        radius={7}
        onMove={(x, y) => {
          set('posa', axisAngle([0, 0], [x, y]));
          set('gamma', Math.hypot(x, y) / (half * SHEAR_LENGTH));
        }}
      />
      <Words at={end} below={-14} place={place}>
        {`γ ${fmt(gamma)} · ${readable(posa, 3)}°`}
      </Words>
    </g>
  );
}

// The handles of a shape: one at its centre and, if the shape has an angle, an ellipse with one at
// the end of its major axis and one at the end of its minor axis. The ellipse has the size of the
// Einstein radius. Without an Einstein radius it has a size that fits the field.
function ShapeHandles(props: ShapesProps) {
  const { handles, half, place } = props;
  const { names, values } = handles;
  const set = setterOf(props);
  const { xpos = 0, ypos = 0, posa = 0 } = values;
  const ratio = values.q === undefined ? 1 : Math.max(0.001, values.q);
  const size = values.theta_e ?? half / 4;
  const [major, minor] = [size / Math.sqrt(ratio), size * Math.sqrt(ratio)];
  const [ux, uy] = directionOf(posa, null);
  const tip: [number, number] = [xpos + major * ux, ypos + major * uy];
  const [cx, cy] = [place.x(xpos), place.y(ypos)];
  return (
    <g>
      {names.posa && (
        <>
          <ellipse
            className={styles.line}
            strokeDasharray="5 4"
            cx={cx}
            cy={cy}
            rx={place.length(major)}
            ry={place.length(minor)}
            transform={`rotate(${-(90 + posa)} ${cx} ${cy})`}
          />
          <Line from={[xpos, ypos]} to={tip} place={place} />
          <Knob
            at={tip}
            place={place}
            radius={7}
            onMove={(x, y) => {
              set('posa', axisAngle([xpos, ypos], [x, y]));
              set('theta_e', Math.hypot(x - xpos, y - ypos) * Math.sqrt(ratio));
            }}
          />
          {names.q && (
            <Knob
              at={[xpos + minor * uy, ypos - minor * ux]}
              place={place}
              radius={6}
              onMove={(x, y) => {
                const across = Math.abs((x - xpos) * uy - (y - ypos) * ux);
                set('q', (across / size) ** 2);
              }}
            />
          )}
          <Words at={[xpos, ypos]} below={24} place={place}>
            {names.theta_e && (
              <>
                θ
                <tspan dy={3} fontSize="0.75em">
                  E
                </tspan>
                <tspan dy={-3}> {fmt(size)}″ · </tspan>
              </>
            )}
            {readable(posa, 3)}°{names.q && ` · q ${fmt(ratio)}`}
          </Words>
        </>
      )}
      <Knob
        at={[xpos, ypos]}
        place={place}
        radius={7}
        onMove={(x, y) => {
          set('xpos', x);
          set('ypos', y);
        }}
      />
    </g>
  );
}

// The position angle of the axis through two positions, from 0 to 180 degrees
const axisAngle = (from: [x: number, y: number], to: [x: number, y: number]) =>
  angleOf([from, to], null) % 180;

const Line = ({
  from,
  to,
  place,
}: {
  from: [x: number, y: number];
  to: [x: number, y: number];
  place: PlaneScale;
}) => (
  <line
    className={styles.line}
    x1={place.x(from[0])}
    y1={place.y(from[1])}
    x2={place.x(to[0])}
    y2={place.y(to[1])}
  />
);

// The space that a text needs on each side of its middle (px)
const WORDS = 66;

// The text of a handle with the values that it sets. The text always stays inside the plane.
const Words = ({
  at: [x, y],
  below,
  place,
  children,
}: {
  at: [x: number, y: number];
  // The distance of the text below the handle (px)
  below: number;
  place: PlaneScale;
  children: ReactNode;
}) => (
  <text
    className={styles.words}
    x={Math.max(WORDS, Math.min(place.width - WORDS, place.x(x)))}
    y={Math.max(16, Math.min(place.width - 8, place.y(y) + below))}
    textAnchor="middle"
  >
    {children}
  </text>
);
