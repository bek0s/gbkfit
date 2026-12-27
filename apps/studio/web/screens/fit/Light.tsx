// The light of the parts of a model at the best fit of a run (see the
// server's /views/setup-fluxes): through each observation of its light in
// pixels, the flux of each galaxy, component and line inside its field,
// its share of the whole, and of a model with dust, its flux without it
// and how much of it the dust takes.
import { useSetupFluxes, type SetupFluxes } from '../../api/queries';
import { significant } from '../../components/format';
import { unitText } from '../../components/units';

// A row of the table of an observation: a galaxy, a component of it, a
// line of that, or the whole, how deep it is (within a row above it), its
// flux, and its flux without the dust (null: no dust, or not known)
interface Row {
  key: string;
  name: string;
  depth: number;
  flux: number;
  undimmed: number | null;
}

type PartFlux = SetupFluxes['parts'][number];

// The parts of fluxes, by a name of each, in their order
function groupBy(parts: PartFlux[], by: 'galaxy' | 'component'): PartFlux[][] {
  const groups = new Map<string | null, PartFlux[]>();
  for (const part of parts) groups.set(part[by], [...(groups.get(part[by]) ?? []), part]);
  return [...groups.values()];
}

// The row of parts in all
function rowOf(key: string, name: string, depth: number, parts: PartFlux[]): Row {
  const undimmed = parts.map((part) => part.undimmed);
  return {
    key,
    name,
    depth,
    flux: parts.reduce((sum, part) => sum + part.flux, 0),
    undimmed: undimmed.every((flux) => flux !== null) ? undimmed.reduce((sum, flux) => sum + flux, 0) : null,
  };
}

// The rows of fluxes: of each galaxy, if several; within it, of each of
// its components, if several; and within that, of each of its lines, if
// several; then the whole, of several
function rowsOfFluxes(fluxes: SetupFluxes): Row[] {
  const galaxies = groupBy(fluxes.parts, 'galaxy');
  const rows = galaxies.flatMap((galaxy, g) => {
    const components = groupBy(galaxy, 'component');
    const named = galaxies.length > 1;
    return [
      ...(named ? [rowOf(`${g}`, galaxy[0].galaxy ?? '', 0, galaxy)] : []),
      ...components.flatMap((lines, c) => {
        // (the one component of a galaxy with a row is that row)
        const own = !named || components.length > 1;
        const depth = Number(named) + Number(own);
        return [
          ...(own ? [rowOf(`${g}.${c}`, lines[0].component ?? 'The galaxy', depth - 1, lines)] : []),
          ...(lines.length > 1 ? lines.map((line, l) => rowOf(`${g}.${c}.${l}`, line.line ?? '', depth, [line])) : []),
        ];
      }),
    ];
  });
  return fluxes.parts.length > 1 ? [...rows, rowOf('whole', 'Everything', 0, fluxes.parts)] : rows;
}

export function LightCard({ path, observations, ready }: { path: string; observations: (string | null)[]; ready: boolean }) {
  // (after the board, whose models the server draws first)
  const seen = useSetupFluxes(path, observations.length, ready);
  // (an observation without light in pixels has no fluxes: null)
  const shown = seen.map((fluxes, i) => ({ fluxes, name: observations[i] ?? `Observation ${i + 1}` })).filter(({ fluxes }) => fluxes.data !== null);
  if (shown.length === 0) return null;
  const parts = Math.max(...shown.map(({ fluxes }) => fluxes.data?.parts.length ?? 0));
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>{parts > 1 ? 'Light of its parts' : 'Its light'}</h2>
        <span className="fx-faint fx-small">the flux inside the field, at the best fit</span>
      </div>
      {shown.map(({ fluxes, name }) => (
        <div key={name}>
          {observations.length > 1 && <p className="fx-light-of">{name}</p>}
          {fluxes.error ? <p className="error fx-pad">{fluxes.error.message}</p> : fluxes.data ? <FluxTable fluxes={fluxes.data} /> : <p className="fx-faint fx-small fx-pad">evaluating…</p>}
        </div>
      ))}
    </div>
  );
}

function FluxTable({ fluxes }: { fluxes: SetupFluxes }) {
  const rows = rowsOfFluxes(fluxes);
  const dusty = rows.some((row) => row.undimmed !== null);
  const percent = (fraction: number) => `${significant(100 * fraction, 2)}%`;
  return (
    <table className="fx-best fx-light">
      <thead>
        <tr>
          <th>Part</th>
          <th className="fx-num" title="Summed over the field and the channels, as the observation sees it">
            Flux
          </th>
          {rows.length > 1 && <th className="fx-num">Share</th>}
          {dusty && (
            <>
              <th className="fx-num" title="The flux of the same model without its dust">
                Without dust
              </th>
              <th className="fx-num">The dust takes</th>
            </>
          )}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ key, name, depth, flux, undimmed }) => (
          <tr key={key} data-whole={key === 'whole' || undefined}>
            <td className="fx-name" style={{ paddingLeft: 6 + 16 * depth }}>
              {name}
            </td>
            <td className="fx-num">
              {significant(flux, 4)} <span className="fx-faint">{unitText(fluxes.unit)}</span>
            </td>
            {rows.length > 1 && <td className="fx-num">{percent(flux / fluxes.total)}</td>}
            {dusty && (
              <>
                <td className="fx-num">{undimmed === null ? '—' : significant(undimmed, 4)}</td>
                <td className="fx-num">{undimmed === null ? '—' : percent(1 - flux / undimmed)}</td>
              </>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
