import styles from './Dot.module.css';

// A dot of a colour (of CSS), beside what is drawn in it
export function Dot({ colour, title }: { colour: string; title?: string }) {
  return <i className={styles.dot} style={{ background: colour }} title={title} />;
}
