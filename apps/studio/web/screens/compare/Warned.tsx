// What is wrong with a result of a comparison, wherever its merits are: the
// worst of it in a few words, all of it on hover (nothing of a result
// without warnings)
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
