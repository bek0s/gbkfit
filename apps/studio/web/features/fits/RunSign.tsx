import clsx from 'clsx';
import type { Signed } from '@/entities/run/states';
import styles from './RunSign.module.css';

// The sign of the state of a run, in its colour, beside what says it in words
export function StateSign({ sign, state }: Pick<Signed, 'sign' | 'state'>) {
  return (
    <i className={styles.sign} data-state={state} aria-hidden="true">
      {sign}
    </i>
  );
}

// The same alone, with what it says on hover: its word, or what is wrong with the run, and
// what is said of it
export function RunSign({ word, sign, state, warning, note }: Signed & { note?: string | null }) {
  return (
    <span
      className={clsx(styles.sign, styles.alone)}
      role="img"
      data-state={state}
      aria-label={word}
      title={[warning ?? word, note].filter(Boolean).join('\n')}
    >
      {sign}
    </span>
  );
}
