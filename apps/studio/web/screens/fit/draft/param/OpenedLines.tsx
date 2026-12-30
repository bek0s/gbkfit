import { clsx } from 'clsx';
import type { ReactNode } from 'react';
import { SEVERAL } from '@/entities/parameter/elements';
import type { Path } from '@/shared/lib/options';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import styles from './OpenedLines.module.css';
import { numberOrNull } from './row';

// The lines of an open row of a parameter, in the columns of the row. They are faint while they do
// not apply.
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

// A line of an open row: its title, and its content in the columns of the value and the limits.
// `isInner` is for an option of the line above. Such a line is indented.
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

// The most characters that the box of a number shows
const CHARS = 8;

// A line with a number of a free parameter: one of its prior, or one that the fitter uses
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
  // The text of the box while no number is given
  unset: string;
  label: string;
  value: unknown;
  isDisabled: boolean;
  isInner?: boolean;
  onChange: (value: number | undefined) => void;
  // What the number amounts to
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
