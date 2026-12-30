import { clsx } from 'clsx';
import type { ReactNode } from 'react';
import { SEVERAL } from '@/entities/parameter/elements';
import type { Path } from '@/shared/lib/options';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import styles from './OpenedLines.module.css';
import { numberOrNull } from './row';

// What opens from the row of a parameter, a line each, in the columns of the row; faint
// while it does not apply
export const OpenedLines = ({
  isOff,
  className,
  children,
}: {
  isOff?: boolean;
  className?: string;
  children: ReactNode;
}) => (
  <div className={clsx(styles.lines, className)} data-off={isOff || undefined}>
    {children}
  </div>
);

// One of them: what it is, and what it holds, in the columns of the value and its
// limits. One of the option over it is set in.
export const OpenedLine = ({
  title,
  about,
  isInner,
  children,
}: {
  title: string;
  about?: string;
  isInner?: boolean;
  children: ReactNode;
}) => (
  <>
    <span className={styles.title} data-inner={isInner || undefined} title={about}>
      {title}
    </span>
    <div className={styles.held}>{children}</div>
  </>
);

// The characters that its box shows, at most
const CHARS = 8;

// A line of a number of a free parameter, of its prior or one that the fitter takes
export function NumberLine({
  path,
  title,
  about,
  unset,
  label,
  value,
  isDisabled,
  isInner,
  onChange,
  children,
}: {
  path: Path;
  title: string;
  about?: string;
  // What it reads as while it is not given
  unset: string;
  label: string;
  value: unknown;
  isDisabled: boolean;
  isInner?: boolean;
  onChange: (value: number | undefined) => void;
  // What it comes to
  children?: ReactNode;
}) {
  const isBad = useProblemsAt(path) === 'error';
  return (
    <OpenedLine title={title} about={about} isInner={isInner}>
      <NumberInput
        value={numberOrNull(value) ?? undefined}
        label={label}
        placeholder={value === SEVERAL ? SEVERAL : isBad ? 'needed' : unset}
        chars={CHARS}
        settled
        invalid={isBad}
        disabled={isDisabled}
        onChange={onChange}
        onClear={() => value !== undefined && onChange(undefined)}
      />
      {children && <span>{children}</span>}
    </OpenedLine>
  );
}
