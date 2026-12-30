import { upperFirst } from '@mantine/hooks';
import { useStartRun, useStopRun } from '@/entities/run/queries';
import { nameInSentence } from '@/entities/run/names';
import type { AnyRun } from '@/shared/api/contract';
import { IconButton } from '@/shared/ui/button/IconButton';
import { PauseIcon, PlayIcon, StopIcon } from '@/shared/ui/icons/icons';
import { useResume, useStop } from './runActions';
import styles from './RunKeys.module.css';

// The buttons that run a fit. A running fit has Pause, if its fitter can resume, and Stop. A paused
// fit has Resume and End. Stop is always in the second place, so that a double click on Run does
// not stop the fit.
export function RunKeys({
  project,
  name,
  latest,
  refusal,
  isChecked,
}: {
  project: string;
  name: string;
  latest: AnyRun | null;
  // Why the fit cannot run, as part of a sentence; null if it can
  refusal: string | null;
  // Whether `refusal` is known yet
  isChecked: boolean;
}) {
  const start = useStartRun(project);
  const stop = useStop(latest);
  const resume = useResume(latest);
  const end = useStopRun();
  const failed = (start.error ?? stop?.error ?? resume?.error ?? end.error)?.message;
  if (latest && stop)
    return (
      <span className={styles.keys}>
        {'progress' in latest && latest.can_resume ? (
          <IconButton
            label={`Pause ${nameInSentence(latest)}`}
            title={failed}
            disabled={stop.isAsked}
            onClick={() => stop.onStop(true)}
          >
            <PauseIcon />
          </IconButton>
        ) : (
          <span />
        )}
        <IconButton
          label={`Stop ${nameInSentence(latest)}`}
          title={failed}
          onClick={() => stop.onStop()}
        >
          <StopIcon />
        </IconButton>
      </span>
    );
  if (latest?.state === 'paused' && resume)
    return (
      <span className={styles.keys}>
        <IconButton
          label={`Resume ${nameInSentence(latest)}`}
          title={failed}
          disabled={resume.isPending}
          onClick={resume.onResume}
        >
          <PlayIcon />
        </IconButton>
        <IconButton
          label={`Stop ${nameInSentence(latest)}`}
          title={failed}
          disabled={end.isPending}
          onClick={() => end.mutate({ runId: latest.id })}
        >
          <StopIcon />
        </IconButton>
      </span>
    );
  return (
    <span className={styles.keys}>
      <IconButton
        label={`Run ${name}`}
        title={failed ?? (refusal !== null ? upperFirst(refusal) : 'Run it on the server')}
        bad={failed !== undefined}
        disabled={refusal !== null || !isChecked || start.isPending}
        onClick={() => start.mutate(name)}
      >
        <PlayIcon />
      </IconButton>
    </span>
  );
}
