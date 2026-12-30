// The spectral axis of a cube, as the user gives what its header leaves to say.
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
  // What the values of an axis are whose header gives it a type that FITS does not define,
  // as the WAVELENGTH of CALIFA: never taken from its name
  kind: SpectralKind | null;
  // The convention of velocities, where the header leaves it open
  convention: DopplerConvention | null;
  // The line that makes channels of wavelengths or frequencies velocities, its unit, and the
  // redshift it is seen at
  line: string;
  unit: string;
  redshift: string;
  // The unit of the axis, where its header gives none or one that is not valid; '' for that
  // of the header
  axisUnit: string;
  // The medium of the wavelengths of optical velocities, where the header does not state it:
  // that of the dataset, or of the record of its preparation. No field sets it.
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

// A choice of an option of a spectral axis, with the library's title
export type AxisChoice = { value: string; title: string };

type Spectrum = 'wavelength' | 'frequency';

// The units offered for the rest of a line, by what the axis is
export const LINE_UNITS: Record<Spectrum, string[]> = {
  wavelength: ['Angstrom', 'nm', 'um', 'm'],
  frequency: ['GHz', 'MHz', 'kHz', 'Hz'],
};

// Whether the channels of an array are of wavelengths or of frequencies, which a rest makes
// velocities, as the library reads them; null for velocities, or without an axis it can read
export function spectralQuantityOf(array: DataArray | undefined): Spectrum | null {
  const quantity = array?.spectral?.quantity;
  return quantity === 'wavelength' || quantity === 'frequency' ? quantity : null;
}

// What the values of an axis span, given the first and the last as its header writes them
// and the unit given to them: from the lowest, velocities in km/s and others in their unit
export function axisRange(values: DataArray['header_range'], unit: string): string | undefined {
  if (!values) return undefined;
  const isVelocity = unit === 'km/s' || unit === 'm/s';
  const scale = unit === 'm/s' ? 1e-3 : 1;
  const [first, last] = values.map((value) => value * scale).sort((a, b) => a - b);
  const text = (value: number) =>
    Math.abs(value) >= 1000 ? grouped(value) : significant(value, 4);
  return `${text(first)} to ${text(last)} ${isVelocity ? 'km/s' : unitText(unit)}`;
}

// The rest of an axis as GBKFIT takes it, as '6628.43 Angstrom': the line at its redshift,
// null while no line is typed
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

// The lines of the catalogue that an axis takes, each with its rest in a unit of the axis as
// the rest of a line is typed: 8 digits, within 0.015 km/s
export function catalogueRests(lines: LineRest[], unit: string): CatalogueRest[] {
  return lines.flatMap(({ name, values }) => {
    const value = values[unit];
    return typeof value === 'number' ? [{ name, rest: String(Number(value.toPrecision(8))) }] : [];
  });
}

// The line of the catalogue whose rest a typed one is, if any
export function catalogueLineOf(rests: CatalogueRest[], line: string): string | null {
  const value = typedNumber(line);
  return rests.find(({ rest }) => Number(rest) === value)?.name ?? null;
}

// The axis of the option spectral of a dataset, or of prep, which takes it alike. What the
// option has that the library does not know is the library's to say.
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

// The option spectral of a dataset of a cube, and of prep, given the array of its data: only
// channels of wavelengths or frequencies have a rest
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
