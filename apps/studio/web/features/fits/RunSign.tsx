import type { Signed } from '@/entities/run/states';
import styles from './RunSign.module.css';

// The sign of the state of a run, in its colour, with what it says on hover: its word, or
// what is wrong with it, and what is said of it
export function RunSign({ word, sign, state, warning, note }: Signed & { note?: string | null }) {
  return (
    <span
      className={styles.sign}
      role="img"
      data-state={state}
      aria-label={word}
      title={[warning ?? word, note].filter(Boolean).join('\n')}
    >
      {sign}
    </span>
  );
}
