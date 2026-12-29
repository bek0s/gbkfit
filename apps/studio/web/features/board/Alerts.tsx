import styles from './Alerts.module.css';

// What is wrong with what a board shows, a line each
export function Alerts({ lines }: { lines: string[] }) {
  return lines.map((line) => (
    <p key={line} className={styles.alert} role="alert">
      {line}
    </p>
  ));
}
