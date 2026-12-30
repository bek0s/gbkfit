import clsx from 'clsx';
import type { ReactNode } from 'react';
import type { Path } from '@/shared/lib/options';
import styles from './ProblemField.module.css';
import { FieldProblems, useProblemHome } from './ProblemsProvider';
import { ProblemTip } from './ProblemTip';

// A field, or a group of fields, in which the user can fix the problems of a path. While there are
// problems, the field has a line at its side. The messages are shown under the pointer, and when
// the user follows a problem to the field. The content of the field can mark the part that has the
// problem (see useProblemsAt).
export function ProblemField({
  path,
  label,
  catches,
  className,
  children,
}: {
  path: Path;
  label: string;
  catches?: Path;
  className?: string;
  children: ReactNode;
}) {
  const home = useProblemHome(path, label, catches);
  return (
    <ProblemTip text={home.messages.join('\n') || null} opened={home.shown || undefined}>
      <div
        ref={home.ref}
        className={clsx(styles.field, className)}
        data-severity={home.severity ?? undefined}
        data-shown={home.shown || undefined}
      >
        <FieldProblems.Provider value={home.problems}>{children}</FieldProblems.Provider>
      </div>
    </ProblemTip>
  );
}
