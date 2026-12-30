import styles from './FreeBox.module.css';

// The box that says whether the fit frees a parameter, or one of its values. It is 'mixed' if only
// some of the values are free.
export const FreeBox = ({
  name,
  free,
  onFree,
}: {
  name: string;
  free: boolean | 'mixed';
  onFree: (isFree: boolean) => void;
}) => (
  <button
    type="button"
    className={styles.free}
    role="checkbox"
    aria-checked={free}
    aria-label={`${name}: free in the fit`}
    title={free === 'mixed' ? 'Free them all (F)' : 'Free or fix (F)'}
    onClick={() => onFree(free !== true)}
  >
    <svg viewBox="0 0 12 12" aria-hidden="true">
      <path d={free === 'mixed' ? 'M2.5 6h7' : 'M2.5 6.5 5 9l4.5-6'} />
    </svg>
  </button>
);
