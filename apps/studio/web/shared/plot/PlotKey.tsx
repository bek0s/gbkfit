// The key under a plot: the name and the look of each line.
import styles from './PlotKey.module.css';
import { cssOf } from './curves';

export interface KeyEntry {
  label: string;
  // The name of a token, e.g. 'cat1', or a CSS colour
  colour: string;
  dash?: string;
  width?: number;
}

export function PlotKey({ entries }: { entries: KeyEntry[] }) {
  return (
    <ul className={styles.key}>
      {entries.map(({ label, ...line }) => (
        <li key={label}>
          <KeyLine {...line} />
          {label}
        </li>
      ))}
    </ul>
  );
}

// A short piece of a line, drawn as in the plot
export function KeyLine({ colour, dash, width = 1.8 }: Omit<KeyEntry, 'label'>) {
  return (
    <svg className={styles.line} viewBox="0 0 22 8" aria-hidden="true">
      <line
        x1="1"
        x2="21"
        y1="4"
        y2="4"
        stroke={cssOf(colour)}
        strokeWidth={Math.min(width, 2.4)}
        strokeDasharray={dash}
      />
    </svg>
  );
}
