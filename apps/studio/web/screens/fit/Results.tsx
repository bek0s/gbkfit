// The result of a run of a fit (see the library's FitResult, fit/result.json
// of the run): whether its fitter ended well, or was stopped, its merits (χ² reduced, χ²,
// AIC, BIC, the values fitted, the evaluations and the time), with what
// makes its best values the starts of the fit; the board at its best fit
// (see Board: its recipe at the best fit, see fittedConfig, evaluated as
// the fit evaluates it, through each observation); its free parameters at the
// best fit with their errors and where each sits in its range (one at a
// bound is flagged); the curves of its galaxy, and its posterior.
import { upperFirst } from '@mantine/hooks';
import { useMemo } from 'react';
import { useFileText, usePiece, useRunCurves, useSetupObserved } from '../../api/queries';
import { duration, grouped, significant } from '../../components/format';
import { unitText } from '../../components/units';
import { CurvePlot, massCurves, type Curve } from '../../components/CurvePlot';
import { keyName } from '../../components/params';
import { Button } from '../../components/ui/basics';
import { isObject } from '../../components/schema';
import { coloursOf, partsOf } from '../galaxy/colours';
import { FitBoard, observationType } from './Board';
import { PosteriorCard } from './Posterior';
import { itemsOf } from './recipe';

interface Product {
  kind: string;
  path: string;
  ids?: Record<string, string>;
}

// The recipe of a run that starts at its best fit, the solution of its
// result (fit/restart.yaml); of one that is still to write it, at the
// lowest chi-square so far (fit/best.yaml), which can be of a point that
// its fitter only tried
export function fittedConfig<P extends { kind?: unknown }>(products: P[]): P | undefined {
  return products.find((p) => p.kind === 'restart_config') ?? products.find((p) => p.kind === 'best_config');
}

export interface Solution {
  free: Record<string, number>;
  elements: Record<string, number>;
  chi2: number | null;
  nresiduals: number | null;
  nfitted: number | null;
  reduced_chi2: number | null;
  aic: number | null;
  bic: number | null;
  covariance?: { std?: Record<string, number>; scaled?: boolean } | null;
}

export interface FitResult {
  params: { properties?: Record<string, unknown> };
  units: Record<string, string>;
  nevals: number;
  time: number;
  success: boolean;
  message: string;
  evidence: { log_z: number; log_z_error: number | null } | null;
  // (of samplers: the 16th, 50th and 84th percentiles of each element)
  posterior: Record<string, [number | null, number | null, number | null]> | null;
  // (its refits that found a best fit, those that failed, and the spread
  // of each element over them)
  bootstrap: { nsamples: number; nfailed: number; std: Record<string, number | null> } | null;
  // (of each dataset, the pixels that a beam covers, if the fit counts
  // them as independent; none of a run of an older version)
  beam_pixels?: (number | null)[];
  solutions: Solution[];
}

// The value of a free parameter of a result, and its errors below and
// above it (null: none): of a sampler, the median of its samples and the
// range that holds 68% of them; of the other fitters, the best fit and
// the error of its covariance. Those of its bootstrap, if it has one,
// come first: the best fit, and its spread over the refits
export interface Estimate {
  value: number;
  below: number | null;
  above: number | null;
}

export function estimateOf(result: FitResult, name: string): Estimate {
  const spread = result.bootstrap?.std[name] ?? null;
  if (spread !== null) return { value: result.solutions[0].free[name], below: spread, above: spread };
  const [low, median, high] = result.posterior?.[name] ?? [null, null, null];
  if (low !== null && median !== null && high !== null) return { value: median, below: median - low, above: high - median };
  const best = result.solutions[0];
  const std = best.covariance?.std?.[name] ?? null;
  return { value: best.free[name], below: std, above: std };
}

// The limit that an estimate is at (null: neither): nearer to it than its
// error (the larger, of the samples of a sampler, which lie on one side of
// it), and than 1/1000 of its range
function limitAt({ value, below, above }: Estimate, min: number, max: number): 'min' | 'max' | null {
  const near = Math.min((max - min) / 1000, Math.max(below ?? Infinity, above ?? Infinity));
  return value - min <= near ? 'min' : max - value <= near ? 'max' : null;
}

// The errors of an estimate as text: ± one error, or, of the samples of a
// sampler, one below and one above
export function errorsText({ below, above }: Estimate): string {
  if (below === null || above === null) return '';
  return below === above ? ` ± ${significant(below, 2)}` : ` −${significant(below, 2)} +${significant(above, 2)}`;
}

export function ResultView({ run, name, products, stopped, onStarts }: { run: string; name: string; products: Product[]; stopped: string | null; onStarts: (values: Record<string, number>) => void }) {
  const file = products.find((p) => p.kind === 'fit_result');
  const text = useFileText(file ? `${run}/${file.path}` : null);
  const result = useMemo(() => (text.data ? (JSON.parse(text.data) as FitResult) : undefined), [text.data]);
  const bestConfig = fittedConfig(products);
  const recipe = usePiece(bestConfig ? `${run}/${bestConfig.path}` : null).data;
  const observations = useRunObservations(run, products, recipe);
  // (the first observation at the best fit, as its board asks for it)
  const seen = useSetupObserved(bestConfig ? `${run}/${bestConfig.path}` : '', bestConfig ? null : undefined, 0);
  if (!file) return <p className="ob-text">The run has no result: it did not end with one.</p>;
  if (text.error) return <p className="error">{text.error.message}</p>;
  if (!result) return <p className="ob-text">Reading the result…</p>;
  const best = result.solutions[0];
  const placement = seen.data?.placement;
  const measured = placement?.vsys && placement.velocity !== null ? { name: placement.vsys, shift: placement.velocity - best?.elements[placement.vsys], by: observations.length > 1 ? (observations[0].name ?? 'the first observation') : 'the data' } : null;
  const posterior = products.find((p) => p.kind === 'posterior');
  return (
    <div className="fx-view-grid">
      {(stopped !== null || !result.success) && (
        <div className="fx-alert">
          <span className="fx-sign">!</span>
          <span>{stopped ?? `The fitter ended without converging: ${result.message}`}</span>
        </div>
      )}
      {best && <Merits result={result} best={best} onStarts={onStarts} />}
      {best && bestConfig && (
        <FitBoard title="At the best fit" name={name} path={`${run}/${bestConfig.path}`} setup={null} observations={observations} model="Best fit" />
      )}
      {best && <BestParams result={result} best={best} measured={measured} stopped={isObject(recipe) && isObject(recipe.bootstrap) && result.bootstrap === null} />}
      {best && <CurvesCard run={run} config={bestConfig} />}
      {best && posterior && <PosteriorCard path={`${run}/${posterior.path}`} free={Object.keys(best.free)} />}
    </div>
  );
}

// The observations of a run: the name of each, as its setup named their
// pieces (see setup.json of the run: their files, that of the setup itself
// of those in place, which have none), and its type, as the recipe of the
// best fit has it, in their order
function useRunObservations(run: string, products: Product[], config: unknown): { name: string | null; type: string | null }[] {
  const setup = products.find((p) => p.kind === 'setup');
  const text = useFileText(setup ? `${run}/${setup.path}` : null);
  return useMemo(() => {
    const sources = text.data ? (JSON.parse(text.data) as { file?: string; observations?: (string | null)[] }) : undefined;
    const items = isObject(config) ? itemsOf(config, 'observations') : [];
    return items.map((item, i) => {
      const file = sources?.observations?.[i];
      const piece = typeof file === 'string' && file !== sources?.file;
      return { name: piece ? (file.split('/').pop() ?? file).replace(/\.(yaml|json)$/, '') : null, type: observationType(item.options) };
    });
  }, [text.data, config]);
}

// What the evidence of a result depends on
export const EVIDENCE_NOTE = 'The evidence: it depends on the priors too, so it compares only fits with the same ranges and priors of the parameters they share';

// The evidence of a result as text (e.g. '−11406.2 ± 0.37')
export function evidenceText({ log_z, log_z_error }: NonNullable<FitResult['evidence']>): string {
  return `${significant(log_z, 6)}${log_z_error === null ? '' : ` ± ${significant(log_z_error, 2)}`}`;
}

// A merit: its label, its value, whether its label is a symbol, which
// keeps its case, and what it is, if it is not plain
type Merit = [string, string, boolean, string?];

// The merits of the best fit, and what makes its values the starts of the
// fit
function Merits({ result, best, onStarts }: { result: FitResult; best: Solution; onStarts: (values: Record<string, number>) => void }) {
  const cells: Merit[] = [
    ['χ²ᵣ', best.reduced_chi2 === null || !Number.isFinite(best.reduced_chi2) ? '—' : significant(best.reduced_chi2, 4), true],
    ['χ²', best.chi2 === null ? '—' : grouped(best.chi2), true],
    ['AIC', best.aic === null ? '—' : grouped(best.aic), false],
    ['BIC', best.bic === null ? '—' : grouped(best.bic), false],
    ...(result.evidence ? [['ln Z', evidenceText(result.evidence), true, EVIDENCE_NOTE] as Merit] : []),
    ['Data', best.nresiduals === null ? '—' : grouped(best.nresiduals), false],
    ['Evaluations', grouped(result.nevals), false],
    ['Time', duration(result.time), false],
  ];
  return (
    <div className="fx-card fx-merits">
      {cells.map(([label, value, symbol, about]) => (
        <div key={label} title={about}>
          <span className="fx-overline" data-symbol={symbol || undefined}>
            {label}
          </span>
          <b>{value}</b>
        </div>
      ))}
      <span className="fx-right">
        <Button kind="small" title="Its best values become the starts of the free parameters (the fit's own; not saved until Save)" onClick={() => onStarts(best.free)}>
          Use as the starts
        </Button>
      </span>
    </div>
  );
}

// The curves of the first galaxy of a run at its best fit: its rotation
// and its circular speeds (see massCurves), with their bands of 1 sigma of
// its posterior, if it has one (see the server's /views/run-curves), in
// the colours its parts have on the screen of a galaxy
function CurvesCard({ run, config }: { run: string; config: Product | undefined }) {
  const [curves] = useRunCurves([run]);
  const info = curves.data;
  const recipe = usePiece(config ? `${run}/${config.path}` : null).data;
  const { components, mass } = partsOf((isObject(recipe) && itemsOf(recipe, 'galaxies')[0]?.options) || {});
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Curves</h2>
        <span className="fx-faint fx-small">of its first galaxy at the best fit{info?.nsamples ? `, ±1σ of ${info.nsamples} samples of its posterior` : ''}</span>
      </div>
      <div className="fx-curves">
        {curves.error ? (
          <p className="error fx-pad">{curves.error.message}</p>
        ) : info ? (
          <CurvePlot curves={withBands(massCurves(info, coloursOf(components), coloursOf(mass)), info)} radius={info.curves.radius ?? []} unit="km/s" empty="No curves: the galaxy has no rotation or mass." />
        ) : (
          <div className="gx-map-wait" />
        )}
      </div>
    </div>
  );
}

// The curves of a run (see useRunCurves)
export type RunCurves = NonNullable<ReturnType<typeof useRunCurves>[number]['data']>;

// Curves of a run, each with its band of its posterior, if it has one
export function withBands(curves: Curve[], info: RunCurves): Curve[] {
  return curves.map((curve) => (info.low[curve.name] && info.high[curve.name] ? { ...curve, band: { low: info.low[curve.name], high: info.high[curve.name] } } : curve));
}

// What the values and the errors of a result are (see estimateOf)
function errorsAre(result: FitResult): string {
  if (result.bootstrap) return `the free ones at the best fit, ± their spread over ${result.bootstrap.nsamples} refits (bootstrap)`;
  if (result.posterior) return 'the free ones: the median of the samples, and the range of 68% of them';
  const covariance = result.solutions[0].covariance;
  return covariance ? `the free ones at the best fit, ± the errors of its covariance${covariance.scaled ? ', scaled by χ²ᵣ' : ''}` : 'the free ones at the best fit';
}

// What to know of the errors of a result (null: nothing): that a beam
// covers many of the pixels they count as independent, unless they are of
// a bootstrap; and that its bootstrap was stopped
function errorsNote(result: FitResult, stopped: boolean): string | null {
  const pixels = Math.max(0, ...(result.beam_pixels ?? []).map((n) => n ?? 0));
  const notes = [
    ...(stopped ? ['its bootstrap was stopped'] : []),
    ...(!result.bootstrap && pixels >= 2 ? [`the errors count each pixel as independent, but a beam covers ${Math.round(pixels)}: about ${significant(Math.sqrt(pixels), 2)} times too small${stopped ? '' : ' (a bootstrap, in the recipe, is not)'}`] : []),
  ];
  return notes.length ? upperFirst(`${notes.join('; ')}.`) : null;
}

// The free parameters with their errors (see estimateOf), where each sits
// in its range (one at a bound flagged), and the range; under them, what
// to know of the errors (stopped: whether its bootstrap was), and the
// fixed ones. A systemic velocity has it as the data measure it too, on
// their axis (measured: how much more than the parameter of this name),
// where that is another number for its error (e.g. radio velocities)
function BestParams({ result, best, measured, stopped }: { result: FitResult; best: Solution; measured: { name: string; shift: number; by: string } | null; stopped: boolean }) {
  const properties = result.params.properties ?? {};
  const sampled = result.posterior !== null && result.bootstrap === null;
  const note = errorsNote(result, stopped);
  const names = Object.keys(best.free);
  const fixedNames = Object.keys(best.elements).filter((name) => !(name in best.free));
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Its values</h2>
        <span className="fx-faint fx-small">{errorsAre(result)}</span>
      </div>
      <table className="fx-best">
        <thead>
          <tr>
            <th>Parameter</th>
            <th className="fx-num">{sampled ? 'Median' : 'Best fit'}</th>
            <th>In its range</th>
            <th className="fx-num">Range</th>
          </tr>
        </thead>
        <tbody>
          {names.map((name) => {
            const property = propertyOf(properties, name);
            const [min, max] = isObject(property) ? [property.min, property.max] : [undefined, undefined];
            const estimate = estimateOf(result, name);
            const value = estimate.value;
            const ranged = typeof min === 'number' && typeof max === 'number' && max > min;
            const span = ranged ? (value - min) / (max - min) : null;
            const bound = ranged ? limitAt(estimate, min, max) : null;
            const unit = unitText(unitOf(result.units, name) ?? null);
            return (
              <tr key={name} data-bound={bound || undefined}>
                <td className="fx-name">{name}</td>
                <td className="fx-num" title={sampled ? `${significant(best.free[name], 4)} at the best fit` : undefined}>
                  {significant(value, 4)}
                  <span className="fx-faint">
                    {errorsText(estimate)} {unit}
                  </span>
                  {measured?.name === name && Math.abs(measured.shift) > (estimate.below ?? 1) / 10 && (
                    <small className="fx-measured" title="The model's velocity is relativistic; the data count theirs as radio or optical velocities, or from another rest">
                      {significant(value + measured.shift, 4)} on the axis of {measured.by}
                    </small>
                  )}
                </td>
                <td>
                  {span !== null ? (
                    <span className="fx-range" title={`${min} to ${max}`}>
                      <i style={{ left: `${Math.min(100, Math.max(0, span * 100))}%` }} />
                      {bound && <em>at its {bound}</em>}
                    </span>
                  ) : (
                    <span className="fx-faint fx-small">no range</span>
                  )}
                </td>
                <td className="fx-num fx-faint">{ranged ? `${significant(min, 4)} … ${significant(max, 4)}` : ''}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {note && (
        <p className="fx-fixed-list" role="note">
          {note}
        </p>
      )}
      {fixedNames.length > 0 && (
        <p className="fx-fixed-list">
          Fixed: {fixedNames.map((name) => `${name} = ${significant(best.elements[name], 4)}`).join(' · ')}
        </p>
      )}
    </div>
  );
}


// The properties of an element of a parameter of a result (e.g.
// 'vt[3]'): its own, else those of its parameter (as the library keys
// them), of a list of one each, its own
function propertyOf(properties: Record<string, unknown>, name: string): unknown {
  if (name in properties) return properties[name];
  const property = properties[keyName(name)];
  const index = Number(name.slice(name.indexOf('[') + 1, -1));
  return Array.isArray(property) && Number.isInteger(index) ? property[index] : property;
}

// The unit of an element of a parameter of a result (e.g. 'vt[3]'): that
// of its parameter, by which the library keys them
export function unitOf(units: Record<string, string>, name: string): string | undefined {
  return units[name] ?? units[keyName(name)];
}
