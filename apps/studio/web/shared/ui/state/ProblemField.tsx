import clsx from 'clsx';
import type { ReactNode } from 'react';
import type { Path } from '@/shared/lib/problems';
import styles from './ProblemField.module.css';
import { FieldProblems, useProblemHome } from './ProblemsProvider';
import { ProblemTip } from './ProblemTip';

// A field (or a group of them) that fixes the problems of a path: marked
// by a rule at its side while it has any, which it says on hover, or
// while it is shown; what it holds can mark the parts they are of (see
// useProblemsAt)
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
