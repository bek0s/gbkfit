import type { ReactNode } from 'react';
import { LinkedSign, UnlinkedSign } from '../icons/signs';
import styles from './Boxes.module.css';

// The boxes of a value that consists of several numbers, side by side. With `single` only the first
// box is shown, across the whole width, because one word stands for all the numbers.
export const Boxes = ({ single, children }: { single?: boolean; children: ReactNode[] }) => (
  <span className={styles.boxes} data-count={children.length} data-single={single || undefined}>
    {children}
  </span>
);

// Two boxes with something between them, e.g. a word
export const BoxPair = ({
  between,
  single,
  children: [first, second],
}: {
  between?: ReactNode;
  single?: boolean;
  children: [ReactNode, ReactNode];
}) => (
  <span
    className={styles.pair}
    data-part={single ? undefined : 'pair'}
    data-single={single || undefined}
  >
    {first}
    {between || <span />}
    {second}
  </span>
);

// The button between two boxes that keeps their numbers equal
export const LinkButton = ({
  linked,
  label,
  title,
  onClick,
}: {
  linked: boolean;
  label: string;
  title: string;
  onClick: () => void;
}) => (
  <button
    type="button"
    className={styles.link}
    aria-pressed={linked}
    aria-label={label}
    title={title}
    onClick={onClick}
  >
    {linked ? <LinkedSign /> : <UnlinkedSign />}
  </button>
);
