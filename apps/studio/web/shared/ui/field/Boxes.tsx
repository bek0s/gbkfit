import type { ReactNode } from 'react';
import { LinkedSign, UnlinkedSign } from '../icons/signs';
import styles from './Boxes.module.css';

// The boxes of a value of several numbers, side by side; or the first alone,
// across them, where one word stands for them all
export const Boxes = ({ single, children }: { single?: boolean; children: ReactNode[] }) => (
  <span className={styles.boxes} data-count={children.length} data-single={single || undefined}>
    {children}
  </span>
);

// Two boxes, and what is between them, e.g. a word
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

// Between two boxes, whether they are kept one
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
