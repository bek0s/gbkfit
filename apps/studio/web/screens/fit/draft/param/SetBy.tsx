import { Line } from './Lines';
import type { FitRowProps } from './row';
import styles from './SetBy.module.css';

// What gives a parameter its properties; the fit's own can go back to what it had
export const SetBy = ({ from, takeOut }: FitRowProps) => (
  <Line title="Set by">
    <span>{from ?? 'nothing yet'}</span>
    {takeOut && (
      <button type="button" className={styles.out} onClick={takeOut.onClick}>
        {takeOut.text}
      </button>
    )}
  </Line>
);
