// The light of the parts of a model at the best fit of a run. For each observation with light in
// pixels, it gives the flux of each galaxy, component and line inside the field, and its share of
// the whole. For a model with dust, it also gives the flux without the dust and how much of it the
// dust takes.
import type { Light, PartLight } from '@/shared/api/contract';
import { readable, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import styles from './Light.module.css';

// A row of the table of an observation: a galaxy, a component, a line or the whole. `depth` says
// how far it is indented under the rows above it. `unattenuated` is its flux without the dust, null
// if there is no dust or if that flux is not known.
interface Row {
  key: string;
  name: string;
  depth: number;
  flux: number;
  unattenuated: number | null;
}

// The parts of the light, grouped by galaxy or by component. The groups keep the order of the
// parts.
function groupBy(parts: PartLight[], by: 'galaxy' | 'component'): PartLight[][] {
  const groups = new Map<string | null, PartLight[]>();
  for (const part of parts) groups.set(part[by], [...(groups.get(part[by]) ?? []), part]);
  return [...groups.values()];
}

// The row of a group of parts, with their total flux
function rowOf(key: string, name: string, depth: number, parts: PartLight[]): Row {
  const unattenuated = parts.map((part) => part.unattenuated_flux);
  return {
    key,
    name,
    depth,
    flux: parts.reduce((sum, part) => sum + part.flux, 0),
    unattenuated: unattenuated.every((flux) => flux !== null)
      ? unattenuated.reduce((sum, flux) => sum + flux, 0)
      : null,
  };
}

// The rows of the table. Under each galaxy are its components, and under each component its lines.
// A level with a single entry has no rows of its own. The last row is the whole, if there are
// several parts.
function rowsOf(parts: PartLight[]): Row[] {
  const galaxies = groupBy(parts, 'galaxy');
  const rows = galaxies.flatMap((galaxy, g) => {
    const components = groupBy(galaxy, 'component');
    const named = galaxies.length > 1;
    return [
      ...(named ? [rowOf(`${g}`, galaxy[0].galaxy ?? '', 0, galaxy)] : []),
      ...components.flatMap((lines, c) => {
        // The only component of a galaxy that has a row needs no row of its own
        const own = !named || components.length > 1;
        const depth = Number(named) + Number(own);
        return [
          ...(own
            ? [rowOf(`${g}.${c}`, lines[0].component ?? 'The galaxy', depth - 1, lines)]
            : []),
          ...(lines.length > 1
            ? lines.map((line, l) => rowOf(`${g}.${c}.${l}`, line.line ?? '', depth, [line]))
            : []),
        ];
      }),
    ];
  });
  return parts.length > 1 ? [...rows, rowOf('whole', 'Everything', 0, parts)] : rows;
}

export function LightTable({ light: { unit, total, parts } }: { light: Light }) {
  const rows = rowsOf(parts);
  const dusty = rows.some((row) => row.unattenuated !== null);
  const percent = (fraction: number) => `${significant(100 * fraction, 2)}%`;
  return (
    <table className={styles.light}>
      <thead>
        <tr>
          <th>Part</th>
          <th>Flux</th>
          {rows.length > 1 && <th>Share</th>}
          {dusty && (
            <>
              <th title="The flux of the same model without its dust">Without dust</th>
              <th title="How much of the flux the dust takes">Dimmed</th>
            </>
          )}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ key, name, depth, flux, unattenuated }) => (
          <tr key={key} data-whole={key === 'whole' || undefined}>
            <td style={{ paddingLeft: 14 * depth }}>{name}</td>
            <td>
              {readable(flux, 4)} <i>{unitText(unit)}</i>
            </td>
            {rows.length > 1 && <td>{percent(flux / total!)}</td>}
            {dusty && (
              <>
                <td>{unattenuated === null ? '–' : significant(unattenuated, 4)}</td>
                <td>{unattenuated === null ? '–' : percent(1 - flux / unattenuated)}</td>
              </>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
