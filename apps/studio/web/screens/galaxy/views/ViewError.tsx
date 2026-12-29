import styles from './ViewError.module.css';

// Why there is no next picture of a view of a galaxy, at the foot of its last one
export const ViewError = ({ message }: { message: string }) => (
  <p className={styles.error}>{message}</p>
);
