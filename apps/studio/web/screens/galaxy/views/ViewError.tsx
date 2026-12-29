// Why a view of a galaxy cannot be drawn: in its middle, or, over its last
// picture, at the foot of it.
import styles from './ViewError.module.css';

export function ViewError({ message, over }: { message: string; over?: boolean }) {
  return (
    <p className={styles.error} data-over={over || undefined}>
      {message}
    </p>
  );
}
