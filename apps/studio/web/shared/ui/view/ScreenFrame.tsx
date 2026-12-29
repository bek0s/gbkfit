import clsx from 'clsx';
import type { ReactNode } from 'react';
import { Failure, Note } from '../state/Note';
import styles from './ScreenFrame.module.css';

// A screen: its head, over what it shows, which is as tall as the stage leaves
export const ScreenFrame = ({
  className,
  children,
}: {
  // Of what its parts share, e.g. a width
  className?: string;
  children: ReactNode;
}) => <section className={clsx(styles.screen, className)}>{children}</section>;

// Under the head of a screen: why what it shows cannot be read, or that it is
// being read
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
