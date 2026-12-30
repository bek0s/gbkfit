import clsx from 'clsx';
import type { ReactNode } from 'react';
import { Failure, Note } from '../state/Note';
import styles from './ScreenFrame.module.css';

// A screen, which takes the whole height under the bar at the top
export const ScreenFrame = ({
  className,
  children,
}: {
  // For what the parts of the screen share, e.g. a width
  className?: string;
  children: ReactNode;
}) => <section className={clsx(styles.screen, className)}>{children}</section>;

// The message under the head of a screen that is still loading or cannot be read. `reading` names
// what is loading.
export function ScreenState({
  error,
  reading,
}: {
  error?: string | null;
  reading?: string | false;
}) {
  if (error) return <Failure className={styles.state}>{error}</Failure>;
  return reading && <Note className={styles.state}>Reading {reading}…</Note>;
}
