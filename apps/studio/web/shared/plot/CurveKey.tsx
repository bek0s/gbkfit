// The key of curves, under their plot.
import styles from './CurveKey.module.css';
import { cssOf, type Curve } from './curves';

interface Entry {
  label: string;
  colour: string;
  dash?: string;
  width?: number;
}

// Of the curves of components, the colour of each component, and apart, what
// their dashes mean; of the others, each
function entriesOf(curves: Curve[]): Entry[] {
  const grouped = curves.filter(({ group }) => group !== undefined);
  const groups = new Map(grouped.map(({ group, colour }) => [group!, colour]));
  const meant = grouped.filter(({ meaning }) => meaning !== undefined);
  const meanings = new Map(meant.map((curve) => [curve.meaning!, curve]));
  return [
    ...[...groups].map(([label, colour]) => ({ label, colour })),
    ...[...meanings].map(([label, { dash, width }]) => ({ label, colour: 'muted', dash, width })),
    ...curves
      .filter(({ group }) => group === undefined)
      .map(({ label, colour, dash, width }) => ({ label, colour, dash, width })),
  ];
}

export function CurveKey({ curves }: { curves: Curve[] }) {
  return (
    <div className={styles.key}>
      {entriesOf(curves).map(({ label, ...line }, i) => (
        <span key={i}>
          <KeyLine {...line} />
          {label}
        </span>
      ))}
    </div>
  );
}

// A line of a key: of a colour, dash and width
export function KeyLine({ colour, dash, width = 1.8 }: Omit<Entry, 'label'>) {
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
