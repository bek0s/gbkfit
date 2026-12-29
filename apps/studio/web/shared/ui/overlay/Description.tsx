import styles from './Description.module.css';

// What an item of a menu is, under its label
export const Description = ({ text }: { text?: string }) =>
  text && <div className={styles.description}>{text}</div>;
