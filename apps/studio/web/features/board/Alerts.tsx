import styles from './Alerts.module.css';

// The problems of what a board shows, a line each
export function Alerts({ lines }: { lines: string[] }) {
  return lines.map((line) => (
    <p key={line} className={styles.alert} role="alert">
      {line}
    </p>
  ));
}
