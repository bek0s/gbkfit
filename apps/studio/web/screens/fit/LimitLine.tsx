import clsx from 'clsx';
import { limitPlace } from '@/entities/fit/limits';
import styles from './LimitLine.module.css';

// A line from one limit of a parameter to the other, with a mark where each of
// its values is; without a limit, or room between them, the line alone
export const LimitLine = ({
  limits: [min, max],
  values,
  className,
}: {
  limits: [number | null, number | null];
  values: number[];
  className?: string;
}) => (
  <span className={clsx(styles.line, className)}>
    {min !== null &&
      max !== null &&
      max > min &&
      values.map((value, i) => <i key={i} style={{ left: `${limitPlace([min, max], value)}%` }} />)}
  </span>
);
