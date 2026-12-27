// The result of a run of a fit (see the library's FitResult, fit/result.json
// of the run): what is wrong with it, or that it was stopped, its merits
// (χ² reduced, χ², AIC, BIC, the values fitted, the evaluations and the
// time), with what makes its best values the starts of the fit; the board
// at its best fit (see Board: its recipe at the best fit, see
// fittedConfig, evaluated as the fit evaluates it, through each
// observation); its free parameters at the best fit with their errors and
// where each sits in its range (one at a bound is flagged); the flux of
// each part of its model (see LightCard); the curves of its galaxies and
// their components, and its posterior.
import { upperFirst } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import { useComponentTypes, useCurvesOfGalaxies, useFileText, usePiece, useRunCurves, useSetupObserved } from '../../api/queries';
import { duration, grouped, significant } from '../../components/format';
import { unitText } from '../../components/units';
import { CsvButton } from '../../components/CsvButton';
import { MassScales } from '../../components/MassScales';
import { CurvePlot, massCurves, type Curve } from '../../components/CurvePlot';
import { Button } from '../../components/ui/basics';
import { DropMenu } from '../../components/ui/overlays';
import { isObject } from '../../components/schema';
import { coloursOf, partsOf } from '../galaxy/colours';
import { componentName, componentsOf } from '../galaxy/options';
import { motionsOf } from '../galaxy/Profiles';
import { FitBoard, observationType } from './Board';
import { LightCard } from './Light';
import { PosteriorCard } from './Posterior';
import { itemsOf } from './recipe';
import { errorsText, estimateOf, evidenceText, limitOf, propertyOf, rangeOf, rawErrorOf, startOf, unitOf, unmovedOf, valueText, warningsOf, type FitResult, type Solution } from './result';
import { curvesTable, valuesTable } from './resultTables';
import { massValuesOf, useParamFacts, valuesOf, type ResultValue } from './resultValues';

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
  // (of one that was stopped, that it was, not that it did not converge)
  const wrong = [...(stopped === null ? [] : [stopped]), ...warningsOf(result).filter(({ kind }) => stopped === null || kind !== 'not_converged').map(({ message }) => message)];
  return (
    <div className="fx-view-grid">
      {wrong.length > 0 && (
        <div className="fx-alert">
          <span className="fx-sign">!</span>
          <span>
            {wrong.map((line) => (
              <span key={line} className="fx-alert-line">
                {upperFirst(line)}
              </span>
            ))}
          </span>
        </div>
      )}
      {best && <Merits result={result} best={best} onStarts={onStarts} />}
      {best && bestConfig && (
        <FitBoard title="At the best fit" name={name} path={`${run}/${bestConfig.path}`} setup={null} observations={observations} model="Best fit" />
      )}
      {best && <BestParams run={run} recipe={recipe} result={result} best={best} measured={measured} config={bestConfig ? `${run}/${bestConfig.path}` : null} name={name} stopped={isObject(recipe) && isObject(recipe.bootstrap) && result.bootstrap === null} />}
      {best && bestConfig && <LightCard path={`${run}/${bestConfig.path}`} observations={observations.map((o) => o.name)} ready={seen.data !== undefined} />}
      {best && <CurvesCard run={run} name={name} config={bestConfig} />}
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

// What the curves of a run are of: a galaxy (its index), or a component of
// it, by name
interface CurvesOf {
  galaxy: number;
  component: string | null;
}

// The curves of a galaxy of a run at its best fit, chosen if it has
// several parts: its rotation and its circular speeds (see massCurves), or
// of a component, its speeds along each direction and its dispersion; with
// their bands of 1 sigma of its posterior, if it has one (see the server's
// /views/run-curves), in the colours its parts have on the screen of a
// galaxy
function CurvesCard({ run, name, config }: { run: string; name: string; config: Product | undefined }) {
  const [chosen, setChosen] = useState<CurvesOf>({ galaxy: 0, component: null });
  const [curves] = useRunCurves([run], chosen.galaxy);
  const info = curves.data;
  const recipe = usePiece(config ? `${run}/${config.path}` : null).data;
  const types = useComponentTypes().data;
  const galaxies = isObject(recipe) ? itemsOf(recipe, 'galaxies').map((item) => item.options ?? {}) : [];
  const { components, mass } = partsOf(galaxies[chosen.galaxy] ?? {});
  const nameOf = (galaxy: number) => (typeof galaxies[galaxy]?.name === 'string' ? galaxies[galaxy].name : 'the galaxy');
  // (dust does not move)
  const moving = (galaxy: number) => componentsOf(galaxies[galaxy]).map((c, i) => ({ name: componentName(c, i), dust: types?.[String(c.type)]?.role === 'dust' })).filter(({ dust }) => !dust);
  const several = galaxies.length > 1 || (galaxies.length === 1 && moving(0).length > 1);
  const label = ({ galaxy, component }: CurvesOf) => [galaxies.length > 1 || component === null ? nameOf(galaxy) : null, component].filter(Boolean).join('.');
  const entry = (of: CurvesOf, words: string) => ({ label: words, current: of.galaxy === chosen.galaxy && of.component === chosen.component, onClick: () => setChosen(of) });
  const drawn = info ? withBands(chosen.component === null ? massCurves(info, coloursOf(components), coloursOf(mass)) : componentCurves(info, chosen.component, coloursOf(components).get(chosen.component) ?? 'fg2'), info) : [];
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Curves</h2>
        <span className="fx-faint fx-small">at the best fit{info?.nsamples ? `, ±1σ of ${info.nsamples} samples of its posterior` : ''}</span>
        <span className="fx-right">
          {several && (
            <DropMenu
              label="What the curves are of"
              at="end"
              target={
                <button type="button" className="fx-bd-tool" title="The rotation and the mass of a galaxy, or the speeds and the dispersion of a component">
                  Of: {label(chosen)}
                </button>
              }
              entries={galaxies.flatMap((_, galaxy) => [
                entry({ galaxy, component: null }, nameOf(galaxy)),
                ...(moving(galaxy).length > 1 ? moving(galaxy).map(({ name }) => entry({ galaxy, component: name }, label({ galaxy, component: name }))) : []),
              ])}
            />
          )}
          {info && drawn.length > 0 && (
            <CsvButton name={[name, 'curves', ...(chosen.galaxy > 0 || chosen.component !== null ? [label(chosen)] : [])].join('-')} table={() => curvesTable(drawn, info.curves.radius ?? [], 'km/s')} />
          )}
        </span>
      </div>
      <div className="fx-curves">
        {curves.error ? (
          <p className="error fx-pad">{curves.error.message}</p>
        ) : info ? (
          <CurvePlot
            curves={drawn}
            radius={info.curves.radius ?? []}
            unit="km/s"
            empty={chosen.component === null ? 'No curves: the galaxy has no rotation or mass.' : `No curves: ${chosen.component} does not move by traits or by the Jeans equations.`}
          />
        ) : (
          <div className="gx-map-wait" />
        )}
      </div>
    </div>
  );
}

// The curves of a component of the galaxy of a run: its speeds, in its
// colour, and its dispersion, each along its directions (told apart by
// their dashes, if several)
function componentCurves(info: RunCurves, component: string, colour: string): Curve[] {
  const of = (quantity: 'speed' | 'dispersion', paint: string) => {
    const motions = motionsOf(info.curves, quantity).filter((motion) => motion.component === component);
    return motions.map(({ name, word, dash }): Curve => ({ name, label: word === 'isotropic' ? quantity : `${quantity}, ${word}`, colour: paint, values: info.curves[name], dash: motions.length > 1 ? dash : undefined }));
  };
  return [...of('speed', colour), ...of('dispersion', 'fg2')];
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
  if (!covariance) return 'the free ones at the best fit';
  const pixels = beamPixelsOf(result);
  const counted = [...(covariance.raw_std && pixels >= 2 ? [`the ${Math.round(pixels)} pixels of a beam`] : []), ...(covariance.scaled ? ['χ²ᵣ'] : [])];
  return `the free ones at the best fit, ± the errors of its covariance${counted.length ? `, which count ${counted.join(' and ')}` : ''}`;
}

// How many pixels the widest beam of the data of a result covers, if the
// fit counts them as independent (0: it does not)
function beamPixelsOf(result: FitResult): number {
  return Math.max(0, ...(result.beam_pixels ?? []).map((n) => n ?? 0));
}

// What to know of the errors of a result (null: nothing): that a beam
// covers many of the pixels they count as independent (those of a
// posterior, and of a run of an older version); and that its bootstrap was
// stopped
function errorsNote(result: FitResult, stopped: boolean): string | null {
  const pixels = beamPixelsOf(result);
  const counted = result.bootstrap !== null || (result.posterior === null && result.solutions[0].covariance?.raw_std !== undefined);
  const notes = [
    ...(stopped ? ['its bootstrap was stopped'] : []),
    ...(!counted && pixels >= 2 ? [`the errors count each pixel as independent, but a beam covers ${Math.round(pixels)}: about ${significant(Math.sqrt(pixels), 2)} times too small${stopped ? '' : ' (a bootstrap, in the recipe, is not)'}`] : []),
  ];
  return notes.length ? upperFirst(`${notes.join('; ')}.`) : null;
}

// What to do of a value that did not move
const UNMOVED_NOTE =
  'It stayed at its start. If it is an edge (e.g. an inner or outer radius, the width of a bar), the model changes with it in jumps: give it a larger step of the differences (in its row of the recipe, e.g. 0.05), or use a sampler';

// The free parameters with their errors (see estimateOf), where each
// started and sits in its range (one that did not move, or at a bound,
// flagged), and the range; under them, what
// to know of the errors (stopped: whether its bootstrap was), and those
// tied to others, those solved from the data, and the fixed ones. A
// systemic velocity has it as the data measure it too, on their axis
// (measured: how much more than the parameter of this name), where that is
// another number for its error (e.g. radio velocities). They are saved as
// a table (config: the best fit, which says their titles)
function BestParams({ run, recipe, result, best, measured, config, name, stopped }: { run: string; recipe: unknown; result: FitResult; best: Solution; measured: { name: string; shift: number; by: string } | null; config: string | null; name: string; stopped: boolean }) {
  const [facts] = useParamFacts([config]);
  const properties = result.params.properties ?? {};
  const sampled = result.posterior !== null && result.bootstrap === null;
  const note = errorsNote(result, stopped);
  const names = Object.keys(best.free);
  const unmoved = unmovedOf(result);
  const placeIn = ([min, max]: [number, number], value: number) => `${Math.min(100, Math.max(0, (100 * (value - min)) / (max - min)))}%`;
  const values = valuesOf(result, facts);
  const setBy = (state: ResultValue['state']) => values.filter((value) => value.state === state);
  // (each its element, a tied one with its expression, e.g. 'b_vsys = a_vsys')
  const listed = ({ element, value, state }: ResultValue) => [element, ...(state === 'tied' ? [String(propertyOf(properties, element))] : []), significant(value, 4)].join(' = ');
  // (the components of the mass of its galaxies, each with the name of its
  // galaxy, if there are several: what their parameters give of them)
  const galaxies = isObject(recipe) ? itemsOf(recipe, 'galaxies').map((item) => item.options ?? {}) : [];
  const masses = useCurvesOfGalaxies(run, galaxies.length).flatMap(({ data }, i) => {
    const scales = data?.masses ?? [];
    const galaxy = galaxies.length > 1 ? `${galaxies[i].name ?? `galaxy ${i + 1}`}.` : '';
    return [...new Set(scales.map((scale) => scale.component))].map((component) => ({ label: `${galaxy}${component}`, scales: scales.filter((scale) => scale.component === component) }));
  });
  return (
    <div className="fx-card">
      <div className="fx-card-head">
        <h2>Its values</h2>
        <span className="fx-faint fx-small">{errorsAre(result)}</span>
        <span className="fx-right">
          <CsvButton name={`${name}-values`} table={() => valuesTable([...values, ...masses.flatMap(massValuesOf)])} />
        </span>
      </div>
      <table className="fx-best">
        <thead>
          <tr>
            <th>Parameter</th>
            <th className="fx-num">{sampled ? 'Median' : 'Best fit'}</th>
            {!sampled && <th className="fx-num">Start</th>}
            <th>In its range</th>
            <th className="fx-num">Range</th>
          </tr>
        </thead>
        <tbody>
          {names.map((name) => {
            const estimate = estimateOf(result, name);
            const value = estimate.value;
            const range = rangeOf(result, name);
            const start = startOf(result, name);
            const bound = limitOf(result, name);
            const raw = rawErrorOf(result, name);
            const unconstrained = estimate.below === null && best.covariance?.unconstrained?.includes(name);
            const unit = unitText(unitOf(result.units, name) ?? null);
            return (
              <tr key={name} data-flagged={bound !== null || unmoved.has(name) || undefined}>
                <td className="fx-name">{name}</td>
                <td className="fx-num" title={sampled ? `${significant(best.free[name], 4)} at the best fit` : undefined}>
                  {valueText(estimate)}
                  <span className="fx-faint" title={raw === null ? undefined : `± ${significant(raw, 2)} if every pixel were independent, and the errors of the data right`}>
                    {errorsText(estimate)} {unit}
                  </span>
                  {unconstrained && (
                    <small className="fx-measured" title="The data do not constrain it, alone or with others: many values of it fit as well as this one">
                      no error: not constrained
                    </small>
                  )}
                  {measured?.name === name && Math.abs(measured.shift) > (estimate.below ?? 1) / 10 && (
                    <small className="fx-measured" title="The model's velocity is relativistic; the data count theirs as radio or optical velocities, or from another rest">
                      {valueText({ ...estimate, value: value + measured.shift })} on the axis of {measured.by}
                    </small>
                  )}
                </td>
                {!sampled && <td className="fx-num fx-faint">{start === null ? '—' : significant(start, 4)}</td>}
                <td>
                  {range !== null ? (
                    <span className="fx-range" title={`${range[0]} to ${range[1]}${start === null ? '' : `; the faint mark: its start, ${significant(start, 4)}`}`}>
                      {start !== null && <i className="fx-range-start" style={{ left: placeIn(range, start) }} />}
                      <i style={{ left: placeIn(range, value) }} />
                    </span>
                  ) : (
                    <span className="fx-faint fx-small">no range</span>
                  )}
                  {bound !== null ? (
                    <em className="fx-flag">at its {bound}</em>
                  ) : (
                    unmoved.has(name) && (
                      <em className="fx-flag" title={UNMOVED_NOTE}>
                        did not move
                      </em>
                    )
                  )}
                </td>
                <td className="fx-num fx-faint">{range && `${significant(range[0], 4)} … ${significant(range[1], 4)}`}</td>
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
      {setBy('derived').length > 0 && (
        <p className="fx-fixed-list">
          Derived:{' '}
          {setBy('derived')
            .map((value) => `${value.element} = ${valueText(value)}${errorsText(value)} ${unitText(value.unit)}`.trim())
            .join(' · ')}
        </p>
      )}
      {setBy('tied').length > 0 && <p className="fx-fixed-list">Tied: {setBy('tied').map(listed).join(' · ')}</p>}
      {masses.map(({ label, scales }) => (
        <MassScales key={label} label={label} scales={scales} errorsOf={errorsText} />
      ))}
      {setBy('solved').length > 0 && <p className="fx-fixed-list">Solved from the data: {setBy('solved').map(listed).join(' · ')}</p>}
      {setBy('fixed').length > 0 && <p className="fx-fixed-list">Fixed: {setBy('fixed').map(listed).join(' · ')}</p>}
    </div>
  );
}
