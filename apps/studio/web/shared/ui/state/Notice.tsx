// A line under the bar that says what is wrong, or a warning.
import type { ReactNode } from 'react';
import type { Severity } from '@/shared/lib/problems';
import { ProblemSign } from './Problems';

export function Notice({
  severity = 'error',
  children,
}: {
  severity?: Severity;
  children: ReactNode;
}) {
  return (
    <div
      className="app-notice"
      data-severity={severity}
      role={severity === 'error' ? 'alert' : 'status'}
    >
      <ProblemSign severity={severity} />
      {children}
    </div>
  );
}
