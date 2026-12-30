// The posterior of a run of a sampler. It is a corner plot of the samples of the free parameters: a
// histogram of each parameter and the density of each pair (see cornerOf). Under each histogram are
// the median and the errors of the result.
//
// A plot of many parameters is wider than its place, which then scrolls.
import { useElementSize } from '@mantine/hooks';
import { useMemo } from 'react';
import { useRunPosterior } from '@/entities/run/queries';
import { errorsText, valueText } from '@/entities/run/result';
import type { NamedValue } from '@/entities/run/values';
import { BoardBar } from '@/features/board/BoardBar';
import { BoardBody } from '@/features/board/BoardBody';
import type { AnyRun } from '@/shared/api/contract';
import { colourAt, cssColour, useRamp } from '@/shared/design/ramp';
import { unitText } from '@/shared/lib/units';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Figure } from '@/shared/ui/view/Figure';
import { BINS, cornerOf } from './corner';
import styles from './Posterior.module.css';

export function PosteriorView({ run, free }: { run: AnyRun; free: NamedValue[] }) {
  const { data: samples, error } = useRunPosterior(run);
  const sampled = useMemo(
    () =>
      free.flatMap((value) => {
        const own = samples?.get(value.name);
        return own ? [{ value, samples: own }] : [];
      }),
    [free, samples],
  );
  return (
    <>
      <BoardBar ofObservation={false} />
      {sampled.length > 0 ? (
        <BoardBody rolls>
          {() => (
            <Figure title="Posterior" about={`${sampled[0].samples.length} samples`}>
              <CornerPlot sampled={sampled} />
            </Figure>
          )}
        </BoardBody>
      ) : (
        <Empty>{error ? <Failure>{error.message}</Failure> : 'Reading the samples…'}</Empty>
      )}
    </>
  );
}

// CELL: The least and the largest width of a cell.
//
// GAP: The gap between two cells.
//
// LEFT: The room for the names at the left.
//
// All are in px.
const CELL = [92, 220];
const GAP = 8;
const LEFT = 46;

// The height of a line of a name and the width of a character, in px
const LINE = 14;
const CHARACTER = 6;

// Breaks a name between its words into lines that fit in a width in px
function linesOf(name: string, room: number): string[] {
  const lines: string[] = [];
  for (const word of name.split(' ')) {
    const longer = lines.length ? `${lines[lines.length - 1]} ${word}` : word;
    if (lines.length && longer.length * CHARACTER <= room) lines[lines.length - 1] = longer;
    else lines.push(word);
  }
  return lines;
}

// A free parameter and its samples
interface Sampled {
  value: NamedValue;
  samples: Float64Array;
}

function CornerPlot({ sampled }: { sampled: Sampled[] }) {
  const { ref, width } = useElementSize();
  const { stops } = useRamp();
  const { histograms, pairs } = useMemo(
    () => cornerOf(sampled.map(({ samples }) => samples)),
    [sampled],
  );
  const values = sampled.map(({ value }) => value);
  const n = values.length;
  const cell = Math.max(CELL[0], Math.min(CELL[1], Math.floor((width - LEFT - GAP * (n - 1)) / n)));
  const [top, left] = [(k: number) => k * (cell + GAP), (k: number) => LEFT + k * (cell + GAP)];
  const cells = [];
  for (let row = 0; row < n; row++) {
    for (let col = 0; col <= row; col++) {
      const [x, y] = [left(col), top(row)];
      if (row === col) {
        const { counts, most } = histograms[col];
        cells.push(
          <g key={`${row}-${col}`}>
            <rect x={x} y={y} width={cell} height={cell} className={styles.cell} />
            {Array.from(counts, (c, b) => (
              <rect
                key={b}
                x={x + (b * cell) / BINS + 0.5}
                y={y + cell - (c / most) * (cell - 6)}
                width={Math.max(0, cell / BINS - 1)}
                height={(c / most) * (cell - 6)}
                className={styles.bar}
              />
            ))}
          </g>,
        );
      } else {
        const { counts, most } = pairs[row][col];
        cells.push(
          <g key={`${row}-${col}`}>
            <rect x={x} y={y} width={cell} height={cell} className={styles.cell} />
            {Array.from(counts, (c, k) =>
              c === 0 ? null : (
                <rect
                  key={k}
                  x={x + ((k % BINS) * cell) / BINS}
                  y={y + cell - (Math.floor(k / BINS) + 1) * (cell / BINS)}
                  width={cell / BINS + 0.4}
                  height={cell / BINS + 0.4}
                  fill={cssColour(colourAt(stops, 0.15 + 0.85 * Math.sqrt(c / most)))}
                />
              ),
            )}
          </g>,
        );
      }
    }
  }
  return (
    <div className={styles.board} ref={ref}>
      {width > 0 && (
        <div className={styles.corner}>
          <svg
            width={left(n) - GAP}
            height={top(n) - GAP}
            role="img"
            aria-label="The posterior: each free parameter, and each pair"
          >
            {cells}
            {values.slice(1).map(({ name, label }, k) => {
              const middle = top(k + 1) + cell / 2;
              return (
                <g key={name}>
                  <title>{name}</title>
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
            className={styles.columns}
            style={{
              marginLeft: LEFT,
              gridTemplateColumns: `repeat(${n}, ${cell}px)`,
              columnGap: GAP,
            }}
          >
            {values.map((value) => (
              <span key={value.name} title={value.name}>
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
