import type { Severity } from '@/shared/lib/problems';
import styles from './ProblemSign.module.css';

// The sign of a problem, in the colour of how bad it is
export function ProblemSign({ severity }: { severity: Severity }) {
  return (
    <svg className={styles.sign} data-severity={severity} viewBox="0 0 16 16" aria-label={severity}>
      {severity === 'error' ? (
        <>
          <circle cx="8" cy="8" r="6.5" />
          <path d="M8 4.6v4.2M8 11.1v.3" />
        </>
      ) : (
        <>
          <path d="M8 1.9 14.6 13.6H1.4Z" />
          <path d="M8 6.2v3.6M8 11.6v.3" />
        </>
      )}
    </svg>
  );
}
