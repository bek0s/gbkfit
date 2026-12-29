// How the page writes numbers, times, and names within sentences.

// A value to a number of significant digits, without trailing zeros
export function significant(value: number, digits: number): string {
  // (very small or large, with an exponent, e.g. 4.91e-6: short enough for
  // a colour bar or a readout)
  const size = Math.abs(value);
  if (size !== 0 && Number.isFinite(size) && (size < 1e-3 || size >= 1e6)) {
    return value
      .toExponential(digits - 1)
      .replace(/\.?0+e/, 'e')
      .replace('e+', 'e');
  }
  return String(Number(value.toPrecision(digits)));
}

// The same to be read, not typed: with a minus sign as wide as a digit
export function readable(value: number, digits: number): string {
  return significant(value, digits).replace(/^-/, '−');
}

// The coordinate of a channel of an axis of channels (undefined: none
// such): one far smaller than the channels are wide is a residue of its
// arithmetic (e.g. the velocity of the line itself, -4e-11 km/s), which
// is 0
export function channelCoordinate(axis: readonly number[], channel: number): number | undefined {
  const at = axis[channel];
  if (at === undefined || axis.length < 2) return at;
  const width = Math.abs((axis[axis.length - 1] - axis[0]) / (axis.length - 1));
  return Math.abs(at) < 1e-6 * width ? 0 : at;
}

// A value in at most a number of characters (e.g. what a number box shows
// of it): of 6 significant digits, or of as many fewer as fit
export function fitted(value: number, chars: number): string {
  for (let digits = 6; digits > 1; digits--) {
    const text = significant(value, digits);
    if (text.length <= chars) return text;
  }
  return significant(value, 1);
}

// A value short, for a readout or the end of a slider: whole from 100,
// to a tenth from 10, to a hundredth from 0.01, else to 2 digits
export function fmt(value: number): string {
  const size = Math.abs(value);
  return size >= 100
    ? value.toFixed(0)
    : size >= 10
      ? value.toFixed(1)
      : size >= 0.01 || size === 0
        ? value.toFixed(2)
        : String(Number(value.toPrecision(2)));
}

// A time (ISO 8601), short, e.g. in a list: of today, its hour; of this
// year, its day and hour; else its day and year (as given, if it is not
// a time)
export function when(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const today = new Date();
  const time = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  if (date.toDateString() === today.toDateString()) return `today ${time}`;
  if (date.getFullYear() === today.getFullYear())
    return `${date.toLocaleDateString([], { day: 'numeric', month: 'short' })} ${time}`;
  return date.toLocaleDateString([], { day: 'numeric', month: 'short', year: 'numeric' });
}

// A time (ISO 8601) in a word, e.g. on a card: of today, its hour, else
// its day (as given, if it is not a time)
export function whenBriefly(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  if (date.toDateString() === new Date().toDateString())
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return date.toLocaleDateString([], { day: 'numeric', month: 'short' });
}

// A time (ISO 8601) in full, e.g. in a sentence (as given, if it is not
// a time)
export function whenInFull(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

// A whole number, its thousands apart (e.g. 21 175)
export function grouped(value: number): string {
  return Math.round(value)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

// A time in a few words (e.g. '41 s', '14 min 06 s', '2 h 11 min')
export function duration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  const [h, m, s] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60, whole % 60];
  if (h) return `${h} h ${String(m).padStart(2, '0')} min`;
  if (m) return `${m} min ${String(s).padStart(2, '0')} s`;
  return `${s} s`;
}

// A name (e.g. of a kind of block, or of a type of the library) within a
// sentence: lower case, but an acronym, or the name of a person (e.g. 'PSF'
// and 'Jeans spheroid' stay, 'Galaxy' is 'galaxy')
const PEOPLE =
  /^(Blumenthal|Brandt|Burkert|Cautun|Courteau|Dekel|Einasto|Epinat|Gauss|Gnedin|Hanning|Hu-Sawicki|Jeans|Lorentz|Moffat|Newton|Palatini|Poisson|Rix|Sersic|Student|Zhao)/;

export function inSentence(name: string): string {
  return /^[A-Z]{2}/.test(name) || PEOPLE.test(name)
    ? name
    : name.charAt(0).toLowerCase() + name.slice(1);
}

// Round ticks from a low to a high: about count of them, and two at least
// (one tells no scale)
const MOST_TRIES = 8;

export function ticks(low: number, high: number, count: number): number[] {
  const span = high - low || 1;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power;
  const result = [];
  for (let t = Math.ceil(low / step) * step; t <= high + 1e-9 * span; t += step)
    result.push(Math.abs(t) < 1e-9 * step ? 0 : t);
  return result.length < 2 && count < MOST_TRIES ? ticks(low, high, count + 1) : result;
}

// A round tick as text, one of those of an axis (see ticks): to as many
// digits as tell them apart, 3 at least (e.g. 1425 of 1400, 1425, 1450)
export function tickText(value: number, all: number[]): string {
  const size = (v: number) => Math.floor(Math.log10(Math.abs(v)));
  const largest = Math.max(...all.map(Math.abs));
  const digits = all.length > 1 && largest > 0 ? size(largest) - size(all[1] - all[0]) + 2 : 3;
  return readable(value, Math.max(3, digits));
}

// The round number (1, 2 or 5 times a power of 10) at or below a positive
// number
export function niceBelow(x: number): number {
  const power = 10 ** Math.floor(Math.log10(x));
  return ([5, 2, 1].find((m) => m * power <= x * (1 + 1e-9)) ?? 1) * power;
}

// A size in bytes, as people read it
export function sizeText(bytes: number): string {
  const units = ['B', 'kB', 'MB', 'GB', 'TB'];
  const power = Math.min(units.length - 1, Math.floor(Math.log10(Math.max(bytes, 1)) / 3));
  return `${(bytes / 1000 ** power).toFixed(power ? 1 : 0)} ${units[power]}`;
}
