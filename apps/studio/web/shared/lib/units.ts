// The texts of units, written the same way everywhere in the Studio.

/** The unit of velocities, as the server writes it. */
export const KMS = 'km s-1';

// The units that have a symbol, by the names that astropy gives them
const SYMBOLS: Record<string, string> = {
  deg: '°',
  arcsec: '″',
  arcmin: '′',
  Angstrom: 'Å',
  um: 'µm',
  micron: 'µm',
  solMass: 'M☉',
  solLum: 'L☉',
};

// The text of a unit, whatever way the unit is spelled: 'Jy km beam-1 s-1' and 'Jy km / (beam s)'
// are both 'Jy/beam km/s'. Units with a symbol are written as the symbol, powers as superscripts,
// products with a dot and divisions with a slash. A velocity comes last, and a scale becomes a
// power of ten, e.g. '1e-10 m / s2' is '×10⁻¹⁰ m/s²'. A text that is not a unit is returned as it
// is.
export function unitText(unit: string | null | undefined): string {
  if (!unit) return '';
  const ofFunction = /^(dex|mag|dB)\((.*)\)$/.exec(unit);
  if (ofFunction)
    return ofFunction[2] === '1' ? ofFunction[1] : `${ofFunction[1]} ${unitText(ofFunction[2])}`;
  const [, scale, rest] = /^(?:1(?:\.0)?e([+-]?\d+)(?:\s+|$))?(.*)$/.exec(unit)!;
  const powers = powersOf(rest);
  if (powers === null) return unit;
  const isVelocity = powers.get('km') === 1 && powers.get('s') === -1;
  if (isVelocity) ['km', 's'].forEach((name) => powers.delete(name));
  const over = [...powers]
    .filter(([, power]) => power > 0)
    .map(([name, power]) => raised(name, power));
  const under = [...powers]
    .filter(([, power]) => power < 0)
    .map(([name, power]) => `/${raised(name, -power)}`);
  // If the rest of the unit only divides, it is written together with the velocity, e.g. 'km/s/Mpc'
  const parts =
    isVelocity && over.length === 0
      ? [`km/s${under.join('')}`]
      : [
          `${over.join('·') || (under.length > 0 ? '1' : '')}${under.join('')}`,
          isVelocity ? 'km/s' : '',
        ];
  return [scale === undefined ? '' : `×10${superscript(String(Number(scale)))}`, ...parts]
    .filter(Boolean)
    .join(' ');
}

// The power of each name in a unit, in the order of the names. The names can be multiplied by
// spaces or dots, and divided by one name or by a bracket, as in 'Jy / beam' and 'km / (Mpc s)'.
// Returns null for any other spelling.
function powersOf(unit: string): Map<string, number> | null {
  const powers = new Map<string, number>();
  const [over, under, ...more] = unit.split('/').map((part) => part.trim());
  if (more.length > 0) return null;
  for (const [part, sign] of [
    [over, 1],
    [under?.replace(/^\((.*)\)$/, '$1') ?? '', -1],
  ] as const) {
    for (const term of part.split(/[\s.]+/).filter((term) => term !== '' && term !== '1')) {
      const [, name, power] = /^([A-Za-zµ]+)(-?\d+)?$/.exec(term) ?? [];
      if (name === undefined) return null;
      powers.set(name, (powers.get(name) ?? 0) + sign * Number(power ?? 1));
    }
  }
  return powers;
}

function raised(name: string, power: number): string {
  return `${SYMBOLS[name] ?? name}${power === 1 ? '' : superscript(String(power))}`;
}

// A number as superscript digits
function superscript(digits: string): string {
  return [...digits].map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)] ?? (c === '-' ? '⁻' : c)).join('');
}
