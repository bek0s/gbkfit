// The warnings of a result of a comparison, beside its merits. The text has the worst in a few
// words, and its tooltip has all. Without warnings there is no text.
import { warnedText } from '@/entities/run/states';
import type { FitWarning } from '@/shared/api/contract';
import styles from './Warned.module.css';

export function Warned({ warnings }: { warnings: FitWarning[] }) {
  const text = warnedText(warnings);
  return (
    text && (
      <span className={styles.warned} title={warnings.map(({ message }) => message).join('\n')}>
        {text}
      </span>
    )
  );
}
