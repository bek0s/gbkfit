// How the page writes numbers, times, and names within sentences.

// A value to a number of significant digits, without trailing zeros
export function significant(value: number, digits: number): string {
  // A very small or very large value is written with an exponent, e.g. 4.91e-6, to be short enough
  // for a colour bar or a readout
  const size = Math.abs(value);
  if (size !== 0 && Number.isFinite(size) && (size < 1e-3 || size >= 1e6)) {
    return value
      .toExponential(digits - 1)
      .replace(/\.?0+e/, 'e')
      .replace('e+', 'e');
  }
  return String(Number(value.toPrecision(digits)));
}

// The text of a number with a minus sign as wide as a digit
const withMinus = (text: string) => text.replace(/^-/, '−');

// A value to a number of significant digits, to be read and not typed, as its minus sign is not the
// sign on the keyboard
export function readable(value: number, digits: number): string {
  return withMinus(significant(value, digits));
}

// A value to 3 digits, or without decimals from 1000, for a readout with several values
export function short(value: number): string {
  const size = Math.abs(value);
  return size >= 1000 && size < 1e6 ? withMinus(value.toFixed(0)) : readable(value, 3);
}

// The numbers of several axes as one text: a single number if they are all equal, e.g. '6', or all
// of them, e.g. '114 × 100'
export function axesText(values: number[]): string {
  const texts = values.map((value) => significant(value, 6));
  return new Set(texts).size === 1 ? texts[0] : texts.join(' × ');
}

// The coordinate of a channel; undefined if the axis has no such channel. A coordinate that is tiny
// beside the width of a channel, e.g. -4e-11 km/s at the line itself, is a rounding error and is
// returned as 0.
export function channelCoordinate(axis: readonly number[], channel: number): number | undefined {
  const at = axis[channel];
  if (at === undefined || axis.length < 2) return at;
  const width = Math.abs((axis[axis.length - 1] - axis[0]) / (axis.length - 1));
  return Math.abs(at) < 1e-6 * width ? 0 : at;
}

// A value in at most a number of characters, e.g. for a number box. The value has 6 significant
// digits, or as many fewer as needed.
export function fitted(value: number, chars: number): string {
  for (let digits = 6; digits > 1; digits--) {
    const text = significant(value, digits);
    if (text.length <= chars) return text;
  }
  return significant(value, 1);
}

// A short text for a value, for a readout or the end of a slider: no decimals from 100, one from
// 10, two from 0.01, and 2 significant digits for smaller values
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

// A time (ISO 8601) as a short text, e.g. for a list. A time of today shows the hour, a time of
// this year shows the day and the hour, and an older time shows the day and the year. A text that
// is not a time is returned as it is.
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

// A time (ISO 8601) in one or two words, e.g. for a card: the hour if the time is of today,
// otherwise the day. A text that is not a time is returned as it is.
export function whenBriefly(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  if (date.toDateString() === new Date().toDateString())
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return date.toLocaleDateString([], { day: 'numeric', month: 'short' });
}

// A time (ISO 8601) in full, e.g. for a sentence. A text that is not a time is returned as it is.
export function whenInFull(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

// A number rounded to a whole one, with a space between its thousands, e.g. 21 175
export function grouped(value: number): string {
  return Math.round(value)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

// A length of time in a few words, e.g. '41 s', '14 min 06 s' or '2 h 11 min'
export function duration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  const [h, m, s] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60, whole % 60];
  if (h) return `${h} h ${String(m).padStart(2, '0')} min`;
  if (m) return `${m} min ${String(s).padStart(2, '0')} s`;
  return `${s} s`;
}

// The people after whom something in the library is named
const PEOPLE =
  /^(Blumenthal|Brandt|Burkert|Cautun|Courteau|Dekel|Einasto|Epinat|Gauss|Gnedin|Hanning|Hu-Sawicki|Jeans|Lorentz|Moffat|Newton|Palatini|Poisson|Rix|Sersic|Student|Zhao)/;

// A name, e.g. of a type of the library, as it is written within a sentence. 'Galaxy' becomes
// 'galaxy', but an acronym such as 'PSF' and the name of a person, as in 'Jeans spheroid', keep
// their capitals.
export function inSentence(name: string): string {
  return /^[A-Z]{2}/.test(name) || PEOPLE.test(name)
    ? name
    : name.charAt(0).toLowerCase() + name.slice(1);
}

// The singular of a title that is in the plural, e.g. 'PSF' for 'PSFs'
export const singularOf = (title: string) => title.replace(/s$/, '');

// A size in bytes as people read it, e.g. '1.2 MB'
export function sizeText(bytes: number): string {
  const units = ['B', 'kB', 'MB', 'GB', 'TB'];
  const power = Math.min(units.length - 1, Math.floor(Math.log10(Math.max(bytes, 1)) / 3));
  return `${(bytes / 1000 ** power).toFixed(power ? 1 : 0)} ${units[power]}`;
}
