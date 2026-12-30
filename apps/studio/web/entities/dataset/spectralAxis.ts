// The spectral axis of a cube: the options for what its header leaves open.
import type {
  DataArray,
  DopplerConvention,
  LineRest,
  Medium,
  SpectralKind,
  SpectralReading,
} from '@/shared/api/contract';
import { grouped, significant } from '@/shared/lib/format';
import { isObject } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { typedNumber } from './typed';

export interface Spectral {
  // The kind of the axis, for a header with a type that FITS does not define, e.g. WAVELENGTH in
  // files of CALIFA. It is never guessed from the name.
  kind: SpectralKind | null;
  // The convention of the velocities, if the header does not give it
  convention: DopplerConvention | null;
  // The rest of the line that converts wavelengths or frequencies to velocities, its unit, and the
  // redshift of the line
  line: string;
  unit: string;
  redshift: string;
  // The unit of the axis, if the header has none or an invalid one; empty to use the unit in the
  // header
  axisUnit: string;
  // The medium of the wavelengths behind optical velocities, if the header does not give it. It
  // comes from a saved dataset or from the record of a preparation. No field sets it.
  medium: Medium | null;
}

export const NO_SPECTRAL: Spectral = {
  kind: null,
  convention: null,
  line: '',
  unit: '',
  redshift: '',
  axisUnit: '',
  medium: null,
};

// A choice for an option of a spectral axis, with the title from the library
export type AxisChoice = { value: string; title: string };

type Spectrum = 'wavelength' | 'frequency';

// The units for the rest of a line
export const LINE_UNITS: Record<Spectrum, string[]> = {
  wavelength: ['Angstrom', 'nm', 'um', 'm'],
  frequency: ['GHz', 'MHz', 'kHz', 'Hz'],
};

// Whether the channels are wavelengths or frequencies, which need a rest to become velocities; null
// for velocities, or if the library cannot read the axis
export function spectralQuantityOf(array: DataArray | undefined): Spectrum | null {
  const quantity = array?.spectral?.quantity;
  return quantity === 'wavelength' || quantity === 'frequency' ? quantity : null;
}

// The range of an axis as text, from the lowest value. `values` are the first and the last value in
// the header, and `unit` is their unit. Velocities are shown in km/s.
export function axisRange(values: DataArray['header_range'], unit: string): string | undefined {
  if (!values) return undefined;
  const isVelocity = unit === 'km/s' || unit === 'm/s';
  const scale = unit === 'm/s' ? 1e-3 : 1;
  const [first, last] = values.map((value) => value * scale).sort((a, b) => a - b);
  const text = (value: number) =>
    Math.abs(value) >= 1000 ? grouped(value) : significant(value, 4);
  return `${text(first)} to ${text(last)} ${isVelocity ? 'km/s' : unitText(unit)}`;
}

// The rest option of the axis, e.g. '6628.43 Angstrom': the rest of the line, shifted by the
// redshift; null until a valid line is typed
export function restOf(spectral: Spectral): string | null {
  const line = typedNumber(spectral.line);
  const z = typedNumber(spectral.redshift) ?? 0;
  if (line === null || !(line > 0) || !Number.isFinite(z) || !spectral.unit) return null;
  const isFrequency = LINE_UNITS.frequency.includes(spectral.unit);
  const rest = isFrequency ? line / (1 + z) : line * (1 + z);
  return `${Number(rest.toPrecision(10))} ${spectral.unit}`;
}

interface CatalogueRest {
  name: string;
  rest: string;
}

// The lines of the catalogue that have a value in this unit. The value is a text with 8 digits,
// like a typed one, which is exact to 0.015 km/s.
export function catalogueRests(lines: LineRest[], unit: string): CatalogueRest[] {
  return lines.flatMap(({ name, values }) => {
    const value = values[unit];
    return typeof value === 'number' ? [{ name, rest: String(Number(value.toPrecision(8))) }] : [];
  });
}

// The name of the line whose rest was typed; null if the catalogue has no such line
export function catalogueLineOf(rests: CatalogueRest[], line: string): string | null {
  const value = typedNumber(line);
  return rests.find(({ rest }) => Number(rest) === value)?.name ?? null;
}

// Read the option `spectral` of a dataset or a preparation. If the option has something unknown,
// the library reports it.
export function spectralOfOptions(options: unknown): Spectral {
  const spectral = isObject(options) ? options : {};
  const text = (value: unknown) => (typeof value === 'string' ? value : null);
  const [line = '', unit = ''] = text(spectral.rest)?.trim().split(/\s+/, 2) ?? [];
  return {
    kind: text(spectral.kind) as SpectralKind | null,
    convention: text(spectral.convention) as DopplerConvention | null,
    line,
    unit,
    redshift: '',
    axisUnit: text(spectral.unit) ?? '',
    medium: text(spectral.medium) as Medium | null,
  };
}

// The option `spectral` for a dataset or a preparation. `data` is the array of the data. A rest is
// only written for wavelengths and frequencies.
export function spectralOptions(spectral: Spectral, data: DataArray | undefined): SpectralReading {
  const { convention, kind, axisUnit, medium } = spectral;
  const rest = spectralQuantityOf(data) !== null ? restOf(spectral) : null;
  return {
    ...(rest !== null && { rest }),
    ...(convention !== null && { convention }),
    ...(kind !== null && { kind }),
    ...(axisUnit && { unit: axisUnit }),
    ...(medium !== null && { medium }),
  };
}
