// A parameter of a galaxy, to set, in what opens from its row (see
// Numbers): one of several values (e.g. one per ring) has its profile,
// whose points are dragged (or drawn across, as with a pen), a slider and
// a box that set all its values at once, and a table of them, each typed,
// or a column of them pasted. One tied to an expression shows it; one set
// otherwise in its params block (e.g. by element) is left as it is.
import { useElementSize } from '@mantine/hooks';
import { useRef, useState } from 'react';
import { significant } from '../../components/format';
import { unitText } from '../../components/units';
import { useSpan } from '../../components/ParamRow';
import { isValid, rangeText, settled, snap, snapStep } from '../../components/values';
import { NumberInput } from '../../components/ui/rows';
import { StepSlider } from '../../components/ui/sliders';
import { elementValues, naturalSpan, sliderReach, type Param, type Setting } from '../../components/params';
import { PasteColumns, ValuesTable } from '../../components/ValuesTable';

export interface ParamFieldProps {
  param: Param;
  label: string;
  setting: Setting;
  // The half-width of the field of the view (arcsec), for the reach of
  // lengths and positions
  field: number;
  // The radii of the rings of its component, for the profile of one value
  // per ring
  rings: number[] | null;
  onValues: (values: number[], gesture: string) => void;
  onUntie: () => void;
}

// (more values than this have no profile)
const MOST_POINTS = 64;

export function ParamField(props: ParamFieldProps) {
  const { param, label, setting, onUntie } = props;
  const unit = unitText(param.unit);
  const head = (
    <div className="gx-param-head">
      <span className="gx-param-name" title={[param.desc, `${param.name} · ${rangeText(param.range)}`].filter(Boolean).join('\n')}>
        {param.title ? (
          <>
            <span className="gx-param-title">{param.title}</span>
            <code>{label}</code>
          </>
        ) : (
          <code className="gx-param-symbol">{label}</code>
        )}
        {param.size > 1 && <small>{props.rings?.length === param.size ? 'per ring' : `${param.size} values`}</small>}
      </span>
    </div>
  );
  if (setting.kind === 'tied') {
    return (
      <div className="gx-param" data-kind="tied">
        {head}
        <div className="gx-tied">
          <code>= {setting.expression}</code>
          <button className="gx-link" onClick={onUntie}>
            untie
          </button>
        </div>
      </div>
    );
  }
  if (setting.kind === 'other') {
    return (
      <div className="gx-param" data-kind="other">
        {head}
        <p className="note">Set in its params block (by element, solved, or by a transform).</p>
      </div>
    );
  }
  return (
    <div className="gx-param" data-kind={setting.kind}>
      {head}
      <Values {...props} setting={setting} unit={unit} />
    </div>
  );
}

// The values, to set: their profile (of not too many), all of them at
// once, and each in a table. The profile and the slider reach as far as
// the values do, or as the slider of one value would (see naturalSpan).
function Values({ param, setting, field, rings, onValues, unit }: ParamFieldProps & { setting: Extract<Setting, { values: number[] }>; unit: string }) {
  const values = elementValues(setting.values.length ? setting.values : [param.default ?? sliderReach(param, field).min], param.size);
  const largest = values.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a));
  const { span, again } = useSpan(largest, () => naturalSpan(param, largest, field), param.name);
  const reach: [number, number] = [Math.min(span[0], ...values), Math.max(span[1], ...values)];
  const radii = rings?.length === param.size ? rings : null;
  const setAll = (value: number) => onValues(Array(param.size).fill(value), param.name);
  const [first] = values;
  const uniform = values.every((v) => v === first);
  const box = { valid: (v: number) => isValid(v, param), allowed: rangeText(param.range), settled: true };
  const take = (_: number, pasted: (number | undefined)[]) => {
    const wrong = pasted.find((v) => v !== undefined && !isValid(v, param));
    if (wrong !== undefined) return `${significant(wrong, 5)}: it can be ${box.allowed}`;
    onValues(
      values.map((v, i) => pasted[i] ?? v),
      `${param.name}/pasted`,
    );
    return null;
  };
  return (
    <PasteColumns size={param.size} radii={radii} onPaste={take}>
      <div className="gx-values">
        {param.size <= MOST_POINTS && <Profile param={param} values={values} radii={radii} reach={reach} unit={unit} onValues={(next) => onValues(next, `${param.name}/profile`)} />}
        <div className="gx-single" data-line={0}>
          <div className="gx-slider">
            <StepSlider
              min={reach[0]}
              max={reach[1]}
              step={snapStep(reach)}
              value={values.reduce((a, b) => a + b, 0) / values.length}
              onChange={(v) => isValid(v, param) && setAll(v)}
              format={(v) => `all ${significant(v, 4)}`}
              label={`${param.name}: every value`}
            />
          </div>
          <NumberInput {...box} value={uniform ? first : undefined} placeholder="all" label={`${param.name}: every value`} onChange={(v) => setAll(settled(v, param) ?? v)} onDone={again} />
          <span className="sh-unit">{unit}</span>
          {param.default !== null && !(uniform && first === param.default) && (
            <button className="gx-reset" title={`Back to its default, ${significant(param.default, 4)}`} onClick={() => setAll(param.default as number)}>
              ↺
            </button>
          )}
        </div>
        <ValuesTable
          size={param.size}
          radii={radii}
          cells={(i) => <NumberInput {...box} value={values[i]} label={`${param.name}: ${radii ? `at ${radii[i]}″` : `value ${i + 1}`}`} onChange={(v) => onValues(values.with(i, settled(v, param) ?? v), `${param.name}/${i}`)} />}
        />
      </div>
    </PasteColumns>
  );
}

// The profile of the values (at the radii of their rings; else in their
// order), over the values that it reaches: a point per value, dragged up
// and down; a drag across draws them.
function Profile({ param, values, radii, reach: [lowest, highest], unit, onValues }: { param: Param; values: number[]; radii: number[] | null; reach: [number, number]; unit: string; onValues: (values: number[]) => void }) {
  const { ref, width } = useElementSize();
  const places = radii ?? values.map((_, i) => i);
  const [hover, setHover] = useState<number | null>(null);
  const drawing = useRef<{ last: number; values: number[] } | null>(null);
  const height = 96;
  const pad = { left: 6, right: 6, top: 8, bottom: 8 };
  const span = places[places.length - 1] - places[0] || 1;
  const x = (p: number) => pad.left + ((p - places[0]) / span) * (width - pad.left - pad.right);
  const y = (v: number) => pad.top + ((highest - v) / (highest - lowest || 1)) * (height - pad.top - pad.bottom);
  // (one that the parameter cannot take, e.g. an end that its range leaves
  // out: the value stays)
  const valueAt = (py: number, value: number) => {
    const at = Math.max(0, Math.min(1, (py - pad.top) / (height - pad.top - pad.bottom)));
    const dragged = snap(highest - at * (highest - lowest), [lowest, highest]);
    return isValid(dragged, param) ? dragged : value;
  };
  const nearestAt = (px: number) => {
    let best = 0;
    for (let i = 1; i < places.length; i++) if (Math.abs(x(places[i]) - px) < Math.abs(x(places[best]) - px)) best = i;
    return best;
  };
  const pointer = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top] as const;
  };
  const path = places.map((p, i) => `${i ? 'L' : 'M'}${x(p).toFixed(1)},${y(values[i]).toFixed(1)}`).join('');
  return (
    <div className="gx-profile">
      <div className="gx-profile-plot" ref={ref}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            onPointerDown={(event) => {
              event.currentTarget.setPointerCapture(event.pointerId);
              const [px, py] = pointer(event);
              const i = nearestAt(px);
              const next = [...values];
              next[i] = valueAt(py, next[i]);
              drawing.current = { last: i, values: next };
              onValues(next);
            }}
            onPointerMove={(event) => {
              const [px, py] = pointer(event);
              const i = nearestAt(px);
              setHover(i);
              const draw = drawing.current;
              if (!draw) return;
              const next = [...draw.values];
              const v = valueAt(py, next[i]);
              // (the rings passed over since the last move: on the line
              // from the last to this one)
              const [a, va] = [draw.last, next[draw.last]];
              for (let j = Math.min(a, i); j <= Math.max(a, i); j++) next[j] = a === i ? v : va + ((v - va) * (j - a)) / (i - a);
              drawing.current = { last: i, values: next };
              onValues(next);
            }}
            onPointerUp={() => (drawing.current = null)}
            onPointerCancel={() => (drawing.current = null)}
            onPointerLeave={() => drawing.current === null && setHover(null)}
          >
            {lowest < 0 && highest > 0 && <line className="gx-axis" x1={pad.left} x2={width - pad.right} y1={y(0)} y2={y(0)} />}
            <path className="gx-profile-line" d={path} />
            {places.map((p, i) => (
              <circle key={i} className="gx-profile-point" data-on={hover === i || undefined} cx={x(p)} cy={y(values[i])} r={hover === i ? 4.5 : 3} />
            ))}
          </svg>
        )}
      </div>
      <span className="gx-profile-read">
        {hover !== null
          ? `${radii ? `ring at ${significant(places[hover], 3)}″` : `value ${hover + 1}`} · ${significant(values[hover], 4)} ${unit}`
          : 'drag a point, or draw across them'}
      </span>
    </div>
  );
}
