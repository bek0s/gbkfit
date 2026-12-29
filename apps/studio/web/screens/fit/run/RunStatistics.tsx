// The statistics of a run (see RunSheet): what is wrong with its result,
// its merits (χ², AIC, BIC, the evidence of a nested sampler), over how
// many data, of each of its observations if several, what its errors are,
// how long it took and with which fitter; and the light of the parts of
// its model.
import { upperFirst } from '@mantine/hooks';
import type { ReactNode } from 'react';
import type { FitRun } from '@/entities/fit/run';
import { useDefs } from '@/entities/library/queries';
import { isObject, titleOf } from '@/entities/library/schema';
import { meritOf, progressText } from '@/entities/run/progress';
import { useRunLight } from '@/entities/run/queries';
import { errorsOf, EVIDENCE_NOTE, evidenceText } from '@/entities/run/result';
import type { AnyRun, EvaluationStatistics, FitResult } from '@/shared/api/contract';
import { duration, grouped, significant, when } from '@/shared/lib/format';
import { Failure, Note } from '@/shared/ui/state/Note';
import { LightTable } from './Light';
import styles from './RunStatistics.module.css';

export function RunStatistics({
  run,
  evaluated,
}: {
  run: FitRun;
  // The statistics of its evaluation, also of each observation (null: not
  // known yet)
  evaluated: EvaluationStatistics | null;
}) {
  const defs = useDefs();
  const { recipe, result } = run;
  const statistics = result?.statistics;
  const { points } = run.progress;
  const progress = progressText(points);
  const last = points.at(-1);
  const fitter =
    isObject(recipe?.fitter) && typeof recipe.fitter.type === 'string'
      ? titleOf(defs, 'fitter', recipe.fitter.type)
      : null;
  const number = (value: number | null | undefined) =>
    value == null || !Number.isFinite(value) ? null : grouped(value);
  // (of one that was stopped, that it was, not that it did not converge)
  const wrong = [
    ...(run.stopped === null ? [] : [run.stopped]),
    ...(result?.warnings ?? [])
      .filter(({ kind }) => run.stopped === null || kind !== 'not_converged')
      .map(({ message }) => message),
  ];
  const isStopped =
    run.state.state === 'stopped' && isObject(recipe?.bootstrap) && result?.bootstrap === null;
  const facts: [string, ReactNode, string?][] = [
    ['χ²ᵣ', statistics?.reduced_chi2 == null ? null : significant(statistics.reduced_chi2, 4)],
    ...((evaluated?.observations.length ?? 0) > 1
      ? evaluated!.observations.map((o, i): [string, ReactNode] => [
          `χ²ᵣ of ${run.observations[i]?.name ?? o.label}`,
          o.chi2_per_point === null ? null : significant(o.chi2_per_point, 4),
        ])
      : []),
    ['χ²', number(statistics?.chi2)],
    ['AIC', number(statistics?.aic)],
    ['BIC', number(statistics?.bic)],
    ['ln Z', result?.evidence ? evidenceText(result.evidence) : null, EVIDENCE_NOTE],
    ['Data points', number(statistics?.npoints)],
    ...(run.isRunning && last && progress
      ? ([
          ['Doing', upperFirst(progress.doing)],
          [`Lowest ${meritOf(points)}`, last.best_chi2?.toPrecision(7)],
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
    ['Time', result ? duration(result.elapsed) : null],
    ['Errors', result && errorsFrom(result)],
    ['Fitter', fitter],
    ['Started', 'created' in run.entry ? when(run.entry.created) : null],
    ['Ended', 'updated' in run.entry ? when(run.entry.updated) : null],
    ['Folder', run.entry.run],
  ];
  const note = result && errorsNote(result, isStopped);
  return (
    <div className={styles.statistics}>
      {wrong.map((line) => (
        <p key={line} className={styles.wrong} role="note">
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
        <p className={styles.wrong} role="note">
          {note}
        </p>
      )}
      {result && run.bestFit && (
        <Light
          run={run.entry}
          observations={run.observations.map(({ name }) => name)}
          isReady={evaluated !== null}
        />
      )}
    </div>
  );
}

// Where the errors of a result are from (null: it has none)
function errorsFrom(result: FitResult): string | null {
  if (result.bootstrap) return `Of ${grouped(result.bootstrap.nsamples)} refits (bootstrap)`;
  const errors = errorsOf(result);
  return errors && `Of the ${errors}`;
}

// What to know of the errors of a result (null: nothing): that a beam
// covers many of the pixels they count as independent (those of a
// posterior, and of a run of an older version); and that its bootstrap was
// stopped
function errorsNote(result: FitResult, isStopped: boolean): string | null {
  const isEachAlone = result.values.some(({ error }) => error?.counts_beam === false);
  const pixels = (isEachAlone && result.beam_pixels) || 0;
  const notes = [
    ...(isStopped ? ['its bootstrap was stopped'] : []),
    ...(pixels >= 2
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
  run,
  observations,
  isReady,
}: {
  run: AnyRun;
  observations: (string | null)[];
  isReady: boolean;
}) {
  const seen = useRunLight(run, observations.length, isReady);
  const shown = seen
    .map((light, i) => ({ light, name: observations[i] ?? `Observation ${i + 1}` }))
    .filter(({ light }) => light.data?.total !== null);
  return shown.map(({ light, name }) => (
    <section key={name}>
      <h3 title="The flux inside the field, summed over the channels, as the observation sees it">
        Light{observations.length > 1 && <span> through {name}</span>}
      </h3>
      {light.error ? (
        <Failure>{light.error.message}</Failure>
      ) : light.data ? (
        <LightTable light={light.data} />
      ) : (
        <Note>Evaluating…</Note>
      )}
    </section>
  ));
}
