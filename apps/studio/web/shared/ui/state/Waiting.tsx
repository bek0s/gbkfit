import clsx from 'clsx';
import styles from './Waiting.module.css';

// The place of a picture that is on its way: a light that passes over it
export const Waiting = ({ className }: { className?: string }) => (
  <div className={clsx(styles.waiting, className)} data-part="waiting" aria-busy="true" />
);
