// A run of a fit as it runs: the reports of its progress (its product
// logs/progress.jsonl, read again every few seconds; see the library's
// FitProgress): what it is doing, the evaluations and the time so far (and
// the time left, of a length known), the best chi-square (or cost) so far
// against the evaluations, and the free values at it.
import { useMemo, useState } from 'react';
import { useFileText, type FitReport } from '../../api/queries';
import { duration, grouped, significant } from '../../components/format';
import { timeLeft } from './time';

interface Report extends FitReport {
  best_chi2: number;
  best: Record<string, number> | null;
}

const DOING: Record<string, string> = { fit: 'fitting', uncertainty: 'the covariance', bootstrap: 'the bootstrap' };

// The reports of the progress of a run (its product at a path; none yet:
// null), asked again every so often while it runs
export function useReports(path: string | null, every: number | false, version: string): Report[] {
  const text = useFileText(path, every, version);
  return useMemo(
    () =>
      (text.data ?? '')
        .split('\n')
        .filter((line) => line.trim())
        .flatMap((line) => {
          try {
            return [JSON.parse(line) as Report];
          } catch {
            return [];
          }
        }),
    [text.data],
  );
}

export function LiveView({ path, version }: { path: string | null; version: string }) {
  const reports = useReports(path, 2000, version);
  const last = reports.at(-1);
  if (!path || !last) return <p className="ob-text">The fit reports its progress as it evaluates its first models…</p>;
  const merit = last.merit === 'chi2' ? 'χ²' : 'cost';
  const left = timeLeft(reports);
  return (
    <div className="fx-view-grid">
      <div className="fx-card fx-merits">
        <div>
          <span className="fx-overline">Doing</span>
          <b>{DOING[last.stage] ?? last.stage}</b>
        </div>
        {last.total !== null && last.done !== null && (
          <div>
            <span className="fx-overline">{last.unit}</span>
            <b>
              {grouped(last.done)} of {grouped(last.total)}
            </b>
          </div>
        )}
        <div>
          <span className="fx-overline">Models</span>
          <b>
            {grouped(last.nevals)}
            {last.stage === 'fit' && last.step_models ? <small> · {grouped(last.step_models)} a step</small> : null}
          </b>
        </div>
        <div>
          <span className="fx-overline">Time</span>
          <b>{duration(last.elapsed)}</b>
        </div>
        {left !== null && (
          <div>
            <span className="fx-overline">Left</span>
            <b>about {duration(left)}</b>
          </div>
        )}
        <div>
          <span className="fx-overline">Best {merit}</span>
          <b>{Number.isFinite(last.best_chi2) ? last.best_chi2.toPrecision(7) : '—'}</b>
        </div>
      </div>
      <div className="fx-live-two">
        <div className="fx-card">
          <div className="fx-card-head">
            <h2>Best {merit}</h2>
            <span className="fx-faint fx-small">against the models evaluated</span>
          </div>
          <Trace reports={reports} merit={merit} />
        </div>
        <div className="fx-card">
          <div className="fx-card-head">
            <h2>Best so far</h2>
            <span className="fx-faint fx-small">the free values at the best {merit}</span>
          </div>
          {last.best ? (
            <table className="fx-best">
              <tbody>
                {Object.entries(last.best).map(([name, value]) => (
                  <tr key={name}>
                    <td className="fx-name">{name}</td>
                    <td className="fx-num">{significant(value, 6)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="ob-text fx-pad">None yet: no model has a finite {merit}.</p>
          )}
        </div>
      </div>
    </div>
  );
}

// The best chi-square against the models evaluated: a line, its ends
// labelled, and the report under the pointer
function Trace({ reports, merit }: { reports: Report[]; merit: string }) {
  const [hover, setHover] = useState<Report | null>(null);
  // (its models: those of the refits of a bootstrap are of other data)
  const points = reports.filter((r) => r.stage !== 'bootstrap' && Number.isFinite(r.best_chi2));
  if (points.length < 2) return <p className="ob-text fx-pad">The line shows from the second report.</p>;
  const xs = points.map((r) => r.nevals);
  const ys = points.map((r) => r.best_chi2);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs) || 1];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  // (as many digits as tell its ends apart, and room for them)
  let digits = 5;
  while (digits < 12 && y0 !== y1 && y0.toPrecision(digits) === y1.toPrecision(digits)) digits++;
  const labels = [y1, y0].map((y) => y.toPrecision(digits));
  const [w, h, left, bottom] = [520, 200, 16 + 7.5 * Math.max(...labels.map((label) => label.length)), 24];
  const sx = (x: number) => left + ((x - x0) / (x1 - x0 || 1)) * (w - left - 8);
  const sy = (y: number) => 8 + (1 - (y - y0) / (y1 - y0 || 1)) * (h - bottom - 8);
  const line = points.map((r) => `${sx(r.nevals).toFixed(1)},${sy(r.best_chi2).toFixed(1)}`).join(' ');
  const pick = (event: React.MouseEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const x = x0 + (((event.clientX - box.left) / box.width) * w - left) / ((w - left - 8) / (x1 - x0 || 1));
    setHover(points.reduce((a, b) => (Math.abs(b.nevals - x) < Math.abs(a.nevals - x) ? b : a)));
  };
  return (
    <div className="fx-trace">
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`The best ${merit} against the models evaluated`} onMouseMove={pick} onMouseLeave={() => setHover(null)}>
        <line x1={left} y1={h - bottom} x2={w - 8} y2={h - bottom} className="fx-trace-axis" />
        <line x1={left} y1={8} x2={left} y2={h - bottom} className="fx-trace-axis" />
        <text x={left - 6} y={sy(y1) + 4} textAnchor="end">
          {labels[0]}
        </text>
        <text x={left - 6} y={sy(y0) + 4} textAnchor="end">
          {labels[1]}
        </text>
        <text x={left} y={h - 6}>
          {x0}
        </text>
        <text x={w - 8} y={h - 6} textAnchor="end">
          {x1} models
        </text>
        <polyline points={line} className="fx-trace-line" />
        {hover && <circle cx={sx(hover.nevals)} cy={sy(hover.best_chi2)} r={4} className="fx-trace-dot" />}
      </svg>
      <span className="fx-trace-read">{hover ? `${hover.nevals} models · ${duration(hover.elapsed)} · best ${merit} ${hover.best_chi2.toPrecision(7)}` : ' '}</span>
    </div>
  );
}
