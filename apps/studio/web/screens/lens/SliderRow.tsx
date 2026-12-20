// A parameter of a lens as a row of its sheet (see ui/rows: its value
// typed, whether a fit frees it, and as it opens, a slider), whose span,
// of no fit range, is that of the slider of a parameter of a galaxy
// (see naturalSpan).
import type { LensParamInfo } from '../../api/client';
import { ParamRow } from '../../components/ui/rows';
import { unitText } from '../../components/units';
import { isObject } from '../../components/schema';
import { naturalSpan } from '../../components/params';

// A parameter as the server describes it (see LensInfo): its name in the
// lens (e.g. main_theta_e) and in its piece (key: theta_e), and its piece
export type LensParam = LensParamInfo;

// The value of a parameter: a number, or free in a range ({value, min,
// max}; see the params block)
export type ParamValue = number | { value?: number; min?: number | null; max?: number | null } | undefined;

// The number of a parameter's value (its default if none)
export function numberOf(param: LensParam, value: ParamValue): number {
  const v = isObject(value) ? value.value : value;
  return typeof v === 'number' ? v : (param.default ?? 0);
}

export function SliderRow({
  param,
  value,
  field,
  open,
  onOpen,
  onChange,
}: {
  param: LensParam;
  value: ParamValue;
  field: number;
  // Whether its name and slider show, and what opens or closes it
  open: boolean;
  onOpen: () => void;
  onChange: (value: ParamValue) => void;
}) {
  const number = numberOf(param, value);
  const free = isObject(value) ? value : null;
  return (
    <ParamRow
      param={param}
      title={param.title ?? param.key}
      value={{ number, free: free !== null, min: free?.min, max: free?.max }}
      natural={naturalSpan(param, [number], field)}
      unit={unitText(param.unit)}
      open={open}
      onOpen={onOpen}
      onValue={(v) => onChange(free ? { ...free, value: v } : v)}
      onFree={(on, span) => onChange(on ? { value: number, min: span[0], max: span[1] } : (free?.value ?? number))}
      onRange={(end, v) => free && onChange({ ...free, [end]: v })}
    />
  );
}
