// The texts of a run of a fit, each a tab beside its pictures (see
// FitBoard): its recipe as it ran, and its log, read again while it runs.
import { logLines } from '@/entities/fit/log';
import type { FitRun } from '@/entities/fit/run';
import { useFileText } from '@/shared/api/queries';
import { Failure, Note } from '@/shared/ui/state/Note';

// (none: what shows without the file)
function TextState({
  path,
  error,
  none,
}: {
  path: string | null;
  error: Error | null;
  none: string;
}) {
  if (error) return <Failure>{error.message}</Failure>;
  return <Note>{path === null ? none : 'Reading…'}</Note>;
}

export function RecipeText({ run }: { run: FitRun }) {
  const path = run.pathOf('config');
  const text = useFileText(path);
  if (text.data === undefined)
    return <TextState path={path} error={text.error} none="No recipe yet" />;
  return <pre className="board-code">{text.data}</pre>;
}

export function LogText({ run }: { run: FitRun }) {
  const path = run.pathOf('log');
  const text = useFileText(path, run.isRunning ? 3000 : false, run.version);
  // (what the job of one that failed wrote, which its log can lack)
  const failure = run.entry.job?.state === 'failed' ? run.entry.job.output : null;
  return (
    <>
      {failure && <pre className="board-code board-failure">{failure}</pre>}
      {text.data === undefined ? (
        !failure && <TextState path={path} error={text.error} none="No log yet" />
      ) : (
        <ol className="fit-log">
          {logLines(text.data).map(({ time, level, message, from }, i) => (
            <li key={i} data-level={level} title={from}>
              <time>{time}</time>
              <span>{level}</span>
              <span>{message}</span>
            </li>
          ))}
        </ol>
      )}
    </>
  );
}
