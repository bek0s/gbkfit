import clsx from 'clsx';
import { limitPlace } from '@/entities/fit/limits';
import styles from './LimitLine.module.css';

// A line between the two limits of a parameter, with a mark at each value and a mark at the start
// value, if this is given. The line has no marks if a limit is missing or both limits are equal.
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
