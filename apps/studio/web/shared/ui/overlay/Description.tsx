import styles from './Description.module.css';

// The description of an item of a menu, under its label
export const Description = ({ text }: { text?: string }) =>
  text && <div className={styles.description}>{text}</div>;
