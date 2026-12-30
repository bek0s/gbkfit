import styles from './Dot.module.css';

// A coloured dot beside the name of something that is drawn in this colour (a CSS colour)
export function Dot({ colour, title }: { colour: string; title?: string }) {
  return <i className={styles.dot} style={{ background: colour }} title={title} />;
}
