// The texts of a run of a fit, each a tab beside its pictures (see
// FitBoard): its recipe as it ran, and its log, read again while it runs.
import type { FitRun } from '@/entities/fit/run';
import { timesOf } from '@/entities/run/log';
import { useRunLog } from '@/entities/run/queries';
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
  return <pre className="fit-text">{text.data}</pre>;
}

export function LogText({ run }: { run: FitRun }) {
  const { data: log, error } = useRunLog(run.entry);
  // (why one failed, which its log can lack, or cannot be read)
  const failure = 'problem' in run.entry ? run.entry.problem : null;
  return (
    <>
      {failure && <pre className="fit-text fit-failure">{failure}</pre>}
      {log?.lines.length ? (
        <ol className="fit-log">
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
