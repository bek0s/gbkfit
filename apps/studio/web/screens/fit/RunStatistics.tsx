// The statistics of a run (see RunSheet): what is wrong with its result,
// its merits (χ², AIC, BIC, the evidence of a nested sampler), over how
// many data, of each of its observations if several, what its errors are,
// how long it took and with which fitter; and the light of the parts of
// its model.
import { upperFirst } from '@mantine/hooks';
import type { ReactNode } from 'react';
import { useSchema, useSetupFluxes, type SetupObserved } from '../../api/queries';
import { duration, grouped, significant, when } from '../../components/format';
import { isObject, titleOf, type Defs } from '../../components/schema';
import { FluxTable } from './Light';
import { meritOf, progressText } from './Live';
import { beamPixelsOf, evidenceText, warningsOf, type FitResult } from './result';
import type { FitRun } from './run';

// What the evidence of a result depends on
export const EVIDENCE_NOTE =
  'The evidence: it depends on the priors too, so it compares only fits with the same ranges and priors of the parameters they share';

export function RunStatistics({
  run,
  merits,
}: {
  run: FitRun;
  merits: SetupObserved['merits'] | null;
}) {
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const result = run.isRunning ? null : run.result;
  const best = result?.solutions[0];
  const progress = progressText(run.reports);
  const last = run.reports.at(-1);
  const fitter =
    isObject(run.config?.fitter) && typeof run.config.fitter.type === 'string'
      ? titleOf(defs, 'fitter', run.config.fitter.type)
      : null;
  const number = (value: number | null | undefined) =>
    value == null || !Number.isFinite(value) ? null : grouped(value);
  // (of one that was stopped, that it was, not that it did not converge)
  const wrong = [
    ...(run.stopped === null ? [] : [run.stopped]),
    ...(result ? warningsOf(result) : [])
      .filter(({ kind }) => run.stopped === null || kind !== 'not_converged')
      .map(({ message }) => message),
  ];
  const isStopped =
    run.state.state === 'stopped' && isObject(run.config?.bootstrap) && result?.bootstrap === null;
  const facts: [string, ReactNode, string?][] = [
    ['χ²ᵣ', best?.reduced_chi2 == null ? null : significant(best.reduced_chi2, 4)],
    ...((merits?.observations.length ?? 0) > 1
      ? merits!.observations.map((o, i): [string, ReactNode] => [
          `χ²ᵣ of ${run.observations[i]?.name ?? o.label}`,
          o.reduced_chi2 === null ? null : significant(o.reduced_chi2, 4),
        ])
      : []),
    ['χ²', number(best?.chi2)],
    ['AIC', number(best?.aic)],
    ['BIC', number(best?.bic)],
    ['ln Z', result?.evidence ? evidenceText(result.evidence) : null, EVIDENCE_NOTE],
    ['Data points', number(best?.nresiduals)],
    ...(run.isRunning && last && progress
      ? ([
          ['Doing', upperFirst(progress.doing)],
          [
            `Lowest ${meritOf(run.reports)}`,
            Number.isFinite(last.best_chi2) ? last.best_chi2.toPrecision(7) : null,
          ],
          ['Evaluations', grouped(last.nevals)],
          [
            'Models a step',
            last.stage === 'fit' && last.step_models ? grouped(last.step_models) : null,
          ],
          ['Time', duration(last.elapsed)],
          ['Left', progress.left],
        ] as [string, ReactNode][])
      : []),
    ['Evaluations', result ? grouped(result.nevals) : null],
    ['Time', result ? duration(result.time) : null],
    ['Errors', result && errorsFrom(result)],
    ['Fitter', fitter],
    ['Started', run.created && when(run.created)],
    ['Ended', run.updated && !run.isRunning ? when(run.updated) : null],
    ['Folder', run.run],
  ];
  const note = result && errorsNote(result, isStopped);
  return (
    <div className="fit-statistics">
      {wrong.map((line) => (
        <p key={line} className="fit-wrong" role="note">
          {upperFirst(line)}
        </p>
      ))}
      <dl>
        {facts
          .filter(([, value]) => value !== null && value !== undefined)
          .map(([name, value, about], i) => (
            <div key={i} title={about}>
              <dt>{name}</dt>
              <dd title={name === 'Folder' ? String(value) : undefined}>{value}</dd>
            </div>
          ))}
      </dl>
      {note && (
        <p className="fit-wrong" role="note">
          {note}
        </p>
      )}
      {result && run.bestPath && (
        <Light
          path={run.bestPath}
          observations={run.observations.map(({ name }) => name)}
          isReady={merits !== null}
        />
      )}
    </div>
  );
}

// Where the errors of a result are from (null: it has none)
function errorsFrom(result: FitResult): string | null {
  if (result.bootstrap) return `Of ${grouped(result.bootstrap.nsamples)} refits (bootstrap)`;
  if (result.posterior) return 'Of the posterior';
  return result.solutions[0]?.covariance ? 'Of the covariance' : null;
}

// What to know of the errors of a result (null: nothing): that a beam
// covers many of the pixels they count as independent (those of a
// posterior, and of a run of an older version); and that its bootstrap was
// stopped
function errorsNote(result: FitResult, isStopped: boolean): string | null {
  const pixels = beamPixelsOf(result);
  const isCounted =
    result.bootstrap !== null ||
    (result.posterior === null && result.solutions[0]?.covariance?.raw_std !== undefined);
  const notes = [
    ...(isStopped ? ['its bootstrap was stopped'] : []),
    ...(!isCounted && pixels >= 2
      ? [
          `its errors are about ${significant(Math.sqrt(pixels), 2)} times too small: they count each pixel as independent, but a beam covers ${Math.round(pixels)}${isStopped ? '' : ' (those of a bootstrap are not)'}`,
        ]
      : []),
  ];
  return notes.length ? upperFirst(notes.join('; ')) : null;
}

// The light of the parts of the model, inside the field of each observation
// (one without light in pixels has none), once the board has its model,
// which the server draws first
function Light({
  path,
  observations,
  isReady,
}: {
  path: string;
  observations: (string | null)[];
  isReady: boolean;
}) {
  const seen = useSetupFluxes(path, observations.length, isReady);
  const shown = seen
    .map((fluxes, i) => ({ fluxes, name: observations[i] ?? `Observation ${i + 1}` }))
    .filter(({ fluxes }) => fluxes.data !== null);
  return shown.map(({ fluxes, name }) => (
    <section key={name}>
      <h3 title="The flux inside the field, summed over the channels, as the observation sees it">
        Light{observations.length > 1 && <span> through {name}</span>}
      </h3>
      {fluxes.error ? (
        <p className="error">{fluxes.error.message}</p>
      ) : fluxes.data ? (
        <FluxTable fluxes={fluxes.data} />
      ) : (
        <p className="note">Evaluating…</p>
      )}
    </section>
  ));
}
