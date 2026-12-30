import { OpenedLine } from './OpenedLines';
import type { FitRowProps } from './row';
import styles from './SetBy.module.css';

// What gives a parameter its properties. If it is the fit, a button takes the properties of the fit
// out again.
export const SetBy = ({ from, takeOut }: FitRowProps) => (
  <OpenedLine title="Set by">
    <span>{from ?? 'nothing yet'}</span>
    {takeOut && (
      <button type="button" className={styles.out} onClick={takeOut.onClick}>
        {takeOut.text}
      </button>
    )}
  </OpenedLine>
);
