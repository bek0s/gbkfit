import { useChangeTexts } from '@/entities/fit/changedSince';
import { nameInSentence } from '@/entities/run/names';
import { signOf } from '@/entities/run/states';
import { NoValue } from '@/features/blocks/BlockTable';
import type { AnyRun } from '@/shared/api/contract';
import { duration, when } from '@/shared/lib/format';
import { PenIcon } from '@/shared/ui/icons/icons';
import styles from './LatestRunCell.module.css';
import { ProgressBar } from './ProgressBar';
import { RunSign } from './RunSign';

// The latest run of a fit: when it started; its state as a sign, in words on hover, with
// how long it took, or while it runs, how far it is; and a pen, if its recipe changed
// since, which says how on hover
export function LatestRunCell({
  project,
  name,
  latest,
  isRead,
}: {
  project: string;
  name: string;
  latest: AnyRun | null;
  // Whether the runs of the fit are known
  isRead: boolean;
}) {
  const changes = useChangeTexts(project, name, latest && 'updated' in latest ? latest.id : null);
  if (latest === null)
    return (
      <td className={styles.latest}>
        <NoValue reading={!isRead} />
      </td>
    );
  return (
    <td className={styles.latest}>
      <span className={styles.run}>
        <span className={styles.when}>
          {'created' in latest && latest.created ? when(latest.created) : <NoValue />}
        </span>
        {'progress' in latest || latest.state === 'starting' ? (
          <ProgressBar progress={'progress' in latest ? latest.progress : null} />
        ) : (
          <RunSign
            {...signOf(latest)}
            note={
              'updated' in latest
                ? duration((Date.parse(latest.updated) - Date.parse(latest.created)) / 1000)
                : null
            }
          />
        )}
        {changes !== null && changes.all.length > 0 && (
          <span
            className={styles.changed}
            role="img"
            aria-label="Changed since"
            title={`Changed after ${nameInSentence(latest)}:\n${changes.all.join('\n')}`}
          >
            <PenIcon />
          </span>
        )}
      </span>
    </td>
  );
}
