import clsx from 'clsx';
import { limitPlace } from '@/entities/fit/limits';
import styles from './LimitLine.module.css';

// A line from one limit of a parameter to the other, with a mark where each of
// its values is, and where it started (null: not told); without a limit, or
// room between them, the line alone
export function LimitLine({
  limits: [min, max],
  values,
  start = null,
  title,
  className,
}: {
  limits: [number | null, number | null];
  values: number[];
  start?: number | null;
  title?: string;
  className?: string;
}) {
  const hasRoom = min !== null && max !== null && max > min;
  const place = (value: number) => ({ left: `${limitPlace([min!, max!], value)}%` });
  return (
    <span className={clsx(styles.line, className)} title={title}>
      {hasRoom && start !== null && <i data-start style={place(start)} />}
      {hasRoom && values.map((value, i) => <i key={i} style={place(value)} />)}
    </span>
  );
}
