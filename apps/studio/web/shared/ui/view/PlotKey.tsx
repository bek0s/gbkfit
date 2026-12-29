import styles from './PlotKey.module.css';

// What the lines of a plot are, under it, each of a colour (a CSS colour)
export function PlotKey({ items }: { items: { label: string; colour: string }[] }) {
  return (
    <ul className={styles.key}>
      {items.map(({ label, colour }) => (
        <li key={label}>
          <i style={{ background: colour }} />
          {label}
        </li>
      ))}
    </ul>
  );
}
