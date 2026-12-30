// A line under the bar at the top with an error or a warning.
import type { ReactNode } from 'react';
import type { Severity } from '@/shared/lib/problems';
import styles from './Notice.module.css';
import { ProblemSign } from './ProblemSign';

export function Notice({
  severity = 'error',
  children,
}: {
  severity?: Severity;
  children: ReactNode;
}) {
  return (
    <div
      className={styles.notice}
      data-severity={severity}
      role={severity === 'error' ? 'alert' : 'status'}
    >
      <ProblemSign severity={severity} />
      {children}
    </div>
  );
}
