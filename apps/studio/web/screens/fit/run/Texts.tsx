// The texts of a run of a fit. Each has a tab beside those of the pictures (see FitBoard). The
// texts are the recipe as it ran, and the log, which is read again while the fit runs.
import clsx from 'clsx';
import type { FitRun } from '@/entities/run/fitRun';
import { timesOf } from '@/entities/run/log';
import { useRunLog, useRunRecipe } from '@/entities/run/queries';
import { Failure, Note } from '@/shared/ui/state/Note';
import styles from './Texts.module.css';

export function RecipeText({ run }: { run: FitRun }) {
  const { data, error } = useRunRecipe(run.recipe && run.entry);
  if (data) return <pre className={styles.text}>{data.text}</pre>;
  if (error) return <Failure>{error.message}</Failure>;
  return <Note>{run.recipe || run.isReading ? 'Reading…' : 'No recipe yet'}</Note>;
}

export function LogText({ run }: { run: FitRun }) {
  const { data: log, error } = useRunLog(run.entry);
  // Why the run failed or cannot be read, and the last lines that it wrote. The log can lack both.
  const problem = 'problem' in run.entry ? run.entry.problem : null;
  const lines = run.lastLines ?? '';
  const failure =
    problem === null || lines.includes(problem) ? lines : `${problem}\n\n${lines}`.trim();
  return (
    <>
      {failure && <pre className={clsx(styles.text, styles.failure)}>{failure}</pre>}
      {log?.lines.length ? (
        <ol className={styles.log}>
          {log.lines.map((line, i) => {
            const { full, hour } = timesOf(line);
            return (
              <li key={i} data-level={line.level} title={full && `${full} · ${line.source}`}>
                <time>{hour}</time>
                <span>{line.level}</span>
                <span>{line.message}</span>
              </li>
            );
          })}
        </ol>
      ) : (
        !failure &&
        (error ? (
          <Failure>{error.message}</Failure>
        ) : (
          <Note>{log ? 'No log yet' : 'Reading…'}</Note>
        ))
      )}
    </>
  );
}
