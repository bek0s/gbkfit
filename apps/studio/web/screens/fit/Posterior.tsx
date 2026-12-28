// The posterior of a run of a sampler (its product fit/posterior.ecsv: a
// table of samples of every parameter, with the weight of each, if of a
// nested sampler): a corner plot of its free parameters, the histogram of
// each and the density of each pair, over the middle 99.4% of their
// samples; the median and the 68% interval of each under its histogram.
import { useElementSize } from '@mantine/hooks';
import { useMemo } from 'react';
import { useFileText } from '../../api/queries';
import { rampColour, rampStops, useColourMap, useScheme } from '../../components/colours';
import { significant } from '../../components/format';
import { PictureName } from '../../components/MapPanel';
import { BoardBar, BoardBody } from '../board/parts';

export function PosteriorView({ path, free }: { path: string; free: string[] }) {
  const text = useFileText(path);
  const table = useMemo(() => (text.data ? equalWeights(parseTable(text.data)) : null), [text.data]);
  const names = free.filter((name) => table?.columns[name] !== undefined);
  return (
    <>
      <BoardBar ofObservation={false} />
      {table && names.length > 0 ? (
        <BoardBody rolls>
          {() => (
            <figure className="board-figure">
              <PictureName title="Posterior" about={`${table.rows} samples`} />
              <Corner names={names} units={names.map((name) => table.units[name] ?? '')} samples={names.map((name) => table.columns[name])} />
            </figure>
          )}
        </BoardBody>
      ) : (
        <div className="board-empty">{text.error ? <p className="error">{text.error.message}</p> : 'Reading the samples…'}</div>
      )}
    </>
  );
}

// An ECSV table of numbers: its columns by name, their units, and the
// number of its rows
function parseTable(text: string) {
  const units: Record<string, string> = {};
  const rows: number[][] = [];
  let names: string[] | null = null;
  for (const line of text.split('\n')) {
    const header = /^# - \{name: ([^,]+), unit: ([^,]+),/.exec(line);
    if (header) units[header[1]] = header[2];
    if (line.startsWith('#') || !line.trim()) continue;
    const parts = line.trim().split(/\s+/);
    if (names === null) names = parts;
    else rows.push(parts.map(Number));
  }
  const columns: Record<string, Float64Array> = {};
  (names ?? []).forEach((name, k) => (columns[name] = Float64Array.from(rows, (row) => row[k])));
  return { columns, units, rows: rows.length };
}

// A table of weighted samples as one of as many of equal weights: those at
// even steps of the weight of the samples before them, so that one of much
// weight comes many times, and one of little may not
function equalWeights(table: ReturnType<typeof parseTable>) {
  const { weight, ...columns } = table.columns;
  if (weight === undefined) return table;
  const total = weight.reduce((sum, w) => sum + w, 0);
  const picked = new Uint32Array(table.rows);
  let [row, before] = [0, weight[0]];
  for (let k = 0; k < table.rows; k++) {
    while (before < ((k + 0.5) / table.rows) * total && row < table.rows - 1) before += weight[++row];
    picked[k] = row;
  }
  return { ...table, columns: Object.fromEntries(Object.entries(columns).map(([name, values]) => [name, Float64Array.from(picked, (r) => values[r])])) };
}

const BINS = 28;

function Corner({ names, units, samples }: { names: string[]; units: string[]; samples: Float64Array[] }) {
  const { ref, width } = useElementSize();
  useScheme();
  useColourMap();
  const n = names.length;
  const [gap, left, bottom] = [8, 36, 52];
  const cell = Math.max(0, Math.min(220, Math.floor((width - left - gap * (n - 1)) / n)));
  const sorted = samples.map((s) => Float64Array.from(s).sort());
  const at = (k: number, q: number) => sorted[k][Math.min(sorted[k].length - 1, Math.floor(sorted[k].length * q))];
  const ranges = sorted.map((_, k) => [at(k, 0.003), at(k, 0.997)] as [number, number]);
  const bin = (value: number, k: number) => Math.floor(((value - ranges[k][0]) / (ranges[k][1] - ranges[k][0] || 1)) * BINS);
  const stops = rampStops(false);
  const cells = [];
  for (let row = 0; row < n; row++) {
    for (let col = 0; col <= row; col++) {
      const [x, y] = [left + col * (cell + gap), row * (cell + gap)];
      if (row === col) {
        const counts = new Array(BINS).fill(0);
        samples[col].forEach((v) => {
          const b = bin(v, col);
          if (b >= 0 && b < BINS) counts[b]++;
        });
        const top = Math.max(...counts, 1);
        cells.push(
          <g key={`${row}-${col}`}>
            <rect x={x} y={y} width={cell} height={cell} className="posterior-cell" />
            {counts.map((c, b) => (
              <rect key={b} x={x + (b * cell) / BINS + 0.5} y={y + cell - (c / top) * (cell - 6)} width={Math.max(0, cell / BINS - 1)} height={(c / top) * (cell - 6)} className="posterior-bar" />
            ))}
          </g>,
        );
      } else {
        const counts = new Array(BINS * BINS).fill(0);
        for (let s = 0; s < samples[0].length; s++) {
          const [bx, by] = [bin(samples[col][s], col), bin(samples[row][s], row)];
          if (bx >= 0 && bx < BINS && by >= 0 && by < BINS) counts[by * BINS + bx]++;
        }
        const top = Math.max(...counts, 1);
        cells.push(
          <g key={`${row}-${col}`}>
            <rect x={x} y={y} width={cell} height={cell} className="posterior-cell" />
            {counts.map((c, k) =>
              c === 0 ? null : (
                <rect key={k} x={x + ((k % BINS) * cell) / BINS} y={y + cell - (Math.floor(k / BINS) + 1) * (cell / BINS)} width={cell / BINS + 0.4} height={cell / BINS + 0.4} fill={`rgb(${rampColour(stops, 0.15 + 0.85 * Math.sqrt(c / top)).join(',')})`} />
              ),
            )}
          </g>,
        );
      }
    }
  }
  const size = n * cell + (n - 1) * gap;
  const short = (v: number) => significant(v, 4);
  return (
    <div className="posterior" ref={ref}>
      {cell > 0 && (
        <svg width={left + size} height={size + bottom} role="img" aria-label="The posterior: each free parameter, and each pair">
          {cells}
          {names.map((name, k) => {
            const [low, mid, high] = [at(k, 0.16), at(k, 0.5), at(k, 0.84)];
            return (
              <g key={name}>
                <text x={left + k * (cell + gap) + cell / 2} y={size + 16} textAnchor="middle">
                  {name}
                  {units[k] ? ` (${units[k]})` : ''}
                </text>
                <text x={left + k * (cell + gap) + cell / 2} y={size + 32} textAnchor="middle" className="posterior-value">
                  {short(mid)} −{short(mid - low)} +{short(high - mid)}
                </text>
              </g>
            );
          })}
          {names.map((name, k) =>
            k === 0 ? null : (
              <text key={name} x={12} y={k * (cell + gap) + cell / 2} textAnchor="middle" transform={`rotate(-90 12 ${k * (cell + gap) + cell / 2})`}>
                {name}
              </text>
            ),
          )}
        </svg>
      )}
    </div>
  );
}
