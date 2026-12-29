// The posterior of a run of a sampler (its product fit/posterior.ecsv: a
// table of samples of every parameter, with the weight of each, if of a
// nested sampler): a corner plot of its free parameters, the histogram of
// each and the density of each pair, over the middle 99.4% of their
// samples; its median and its errors, as its result gives them, under the
// histogram of each.
// One of many parameters is wider than its place, which then scrolls.
import { useElementSize } from '@mantine/hooks';
import { useMemo } from 'react';
import { errorsText, valueText } from '@/entities/fit/result';
import type { NamedValue } from '@/entities/fit/resultValues';
import { BoardBar, BoardBody } from '@/features/board/parts';
import { useFileText } from '@/shared/api/queries';
import { rampColour, rampStops, useColourMap, useScheme } from '@/shared/design/colours';
import { unitText } from '@/shared/lib/units';
import { PictureName } from '@/shared/map/MapPanel';

export function PosteriorView({ path, free }: { path: string; free: NamedValue[] }) {
  const text = useFileText(path);
  const table = useMemo(
    () => (text.data ? equalWeights(parseTable(text.data)) : null),
    [text.data],
  );
  const sampled = free.filter(({ element }) => table?.columns[element] !== undefined);
  return (
    <>
      <BoardBar ofObservation={false} />
      {table && sampled.length > 0 ? (
        <BoardBody rolls>
          {() => (
            <figure className="board-figure">
              <PictureName title="Posterior" about={`${table.rows} samples`} />
              <Corner
                values={sampled}
                samples={sampled.map(({ element }) => table.columns[element])}
              />
            </figure>
          )}
        </BoardBody>
      ) : (
        <div className="board-empty">
          {text.error ? <p className="error">{text.error.message}</p> : 'Reading the samples…'}
        </div>
      )}
    </>
  );
}

// An ECSV table of numbers: its columns by name, and the number of its rows
function parseTable(text: string) {
  const rows: number[][] = [];
  let names: string[] | null = null;
  for (const line of text.split('\n')) {
    if (line.startsWith('#') || !line.trim()) continue;
    const parts = line.trim().split(/\s+/);
    if (names === null) names = parts;
    else rows.push(parts.map(Number));
  }
  const columns: Record<string, Float64Array> = {};
  (names ?? []).forEach((name, k) => (columns[name] = Float64Array.from(rows, (row) => row[k])));
  return { columns, rows: rows.length };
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
    while (before < ((k + 0.5) / table.rows) * total && row < table.rows - 1)
      before += weight[++row];
    picked[k] = row;
  }
  return {
    ...table,
    columns: Object.fromEntries(
      Object.entries(columns).map(([name, values]) => [
        name,
        Float64Array.from(picked, (r) => values[r]),
      ]),
    ),
  };
}

const BINS = 28;

// The width of a cell, at least and at most, the gap between two, and the
// room of the names at the left (px)
const CELL = [92, 220];
const GAP = 8;
const LEFT = 46;

// The height of a line of a name, and the width of its characters (px)
const LINE = 14;
const CHARACTER = 6;

// The lines of a name in so much room (px), broken between its words
function linesOf(name: string, room: number): string[] {
  const lines: string[] = [];
  for (const word of name.split(' ')) {
    const longer = lines.length ? `${lines[lines.length - 1]} ${word}` : word;
    if (lines.length && longer.length * CHARACTER <= room) lines[lines.length - 1] = longer;
    else lines.push(word);
  }
  return lines;
}

function Corner({ values, samples }: { values: NamedValue[]; samples: Float64Array[] }) {
  const { ref, width } = useElementSize();
  useScheme();
  useColourMap();
  const n = values.length;
  const cell = Math.max(CELL[0], Math.min(CELL[1], Math.floor((width - LEFT - GAP * (n - 1)) / n)));
  const [top, left] = [(k: number) => k * (cell + GAP), (k: number) => LEFT + k * (cell + GAP)];
  const sorted = samples.map((s) => Float64Array.from(s).sort());
  const at = (k: number, q: number) =>
    sorted[k][Math.min(sorted[k].length - 1, Math.floor(sorted[k].length * q))];
  const ranges = sorted.map((_, k) => [at(k, 0.003), at(k, 0.997)] as [number, number]);
  const bin = (value: number, k: number) =>
    Math.floor(((value - ranges[k][0]) / (ranges[k][1] - ranges[k][0] || 1)) * BINS);
  const stops = rampStops(false);
  const cells = [];
  for (let row = 0; row < n; row++) {
    for (let col = 0; col <= row; col++) {
      const [x, y] = [left(col), top(row)];
      if (row === col) {
        const counts = Array.from({ length: BINS }, () => 0);
        samples[col].forEach((v) => {
          const b = bin(v, col);
          if (b >= 0 && b < BINS) counts[b]++;
        });
        const most = Math.max(...counts, 1);
        cells.push(
          <g key={`${row}-${col}`}>
            <rect x={x} y={y} width={cell} height={cell} className="posterior-cell" />
            {counts.map((c, b) => (
              <rect
                key={b}
                x={x + (b * cell) / BINS + 0.5}
                y={y + cell - (c / most) * (cell - 6)}
                width={Math.max(0, cell / BINS - 1)}
                height={(c / most) * (cell - 6)}
                className="posterior-bar"
              />
            ))}
          </g>,
        );
      } else {
        const counts = Array.from({ length: BINS * BINS }, () => 0);
        for (let s = 0; s < samples[0].length; s++) {
          const [bx, by] = [bin(samples[col][s], col), bin(samples[row][s], row)];
          if (bx >= 0 && bx < BINS && by >= 0 && by < BINS) counts[by * BINS + bx]++;
        }
        const most = Math.max(...counts, 1);
        cells.push(
          <g key={`${row}-${col}`}>
            <rect x={x} y={y} width={cell} height={cell} className="posterior-cell" />
            {counts.map((c, k) =>
              c === 0 ? null : (
                <rect
                  key={k}
                  x={x + ((k % BINS) * cell) / BINS}
                  y={y + cell - (Math.floor(k / BINS) + 1) * (cell / BINS)}
                  width={cell / BINS + 0.4}
                  height={cell / BINS + 0.4}
                  fill={`rgb(${rampColour(stops, 0.15 + 0.85 * Math.sqrt(c / most)).join(',')})`}
                />
              ),
            )}
          </g>,
        );
      }
    }
  }
  return (
    <div className="posterior" ref={ref}>
      {width > 0 && (
        <div className="posterior-corner">
          <svg
            width={left(n) - GAP}
            height={top(n) - GAP}
            role="img"
            aria-label="The posterior: each free parameter, and each pair"
          >
            {cells}
            {values.slice(1).map(({ element, label }, k) => {
              const middle = top(k + 1) + cell / 2;
              return (
                <g key={element}>
                  <title>{element}</title>
                  {linesOf(label, cell).map((line, i, { length }) => {
                    const x = LEFT - 9 - (length - 1 - i) * LINE;
                    return (
                      <text
                        key={i}
                        x={x}
                        y={middle}
                        textAnchor="middle"
                        transform={`rotate(-90 ${x} ${middle})`}
                      >
                        {line}
                      </text>
                    );
                  })}
                </g>
              );
            })}
          </svg>
          <div
            className="posterior-columns"
            style={{
              marginLeft: LEFT,
              gridTemplateColumns: `repeat(${n}, ${cell}px)`,
              columnGap: GAP,
            }}
          >
            {values.map((value) => (
              <span key={value.element} title={value.element}>
                {value.label}
                {value.unit && ` ${unitText(value.unit)}`}
                <b>
                  {valueText(value)} {errorsText(value)}
                </b>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
