// The units of values as the Studio writes them (see unitText)

/** The unit of velocities, as the server writes it. */
export const KMS = 'km s-1';

// (the names of units that have a symbol)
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

// The units as the Studio writes them, everywhere, however they are given
// (e.g. 'Jy km beam-1 s-1' or 'Jy km / (beam s)' as 'Jy/beam km/s'): by
// their symbols, powers raised, products by a dot, divisions by a slash, a
// velocity last, and a scale as a power of ten (e.g. '1e-10 m / s2' as
// '×10⁻¹⁰ m/s²'); a text that is no unit, as it is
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
  // (a velocity over something, e.g. 'km/s/Mpc', is one with it)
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

// The powers of the names in a unit, in their order: of products by spaces
// or dots, and of divisions, of a name or of a bracket ('Jy / beam',
// 'km / (Mpc s)'); null if it is not one of these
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
