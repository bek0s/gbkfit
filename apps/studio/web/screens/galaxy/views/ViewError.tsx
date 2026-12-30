import styles from './ViewError.module.css';

// The reason why a view has no new picture, at the foot of its last picture
export const ViewError = ({ message }: { message: string }) => (
  <p className={styles.error}>{message}</p>
);
