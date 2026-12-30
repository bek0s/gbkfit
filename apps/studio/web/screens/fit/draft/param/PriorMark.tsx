import { titleOf } from '@/entities/library/schema';
import { freeOption } from '@/entities/parameter/elements';
import { isObject } from '@/shared/lib/options';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import styles from './PriorMark.module.css';
import type { FitRowProps } from './row';
import { priorText } from './words';

// The mark of a prior, a small curve after the title of the parameter. Its tooltip says which prior
// it is.
export function PriorMark({ property, path, defs }: FitRowProps) {
  const isBad = useProblemsAt([...path, 'prior']) === 'error';
  const prior = freeOption(property, 'prior');
  if (prior === undefined) return null;
  const { type, ...options } = isObject(prior) ? prior : {};
  const text =
    type === undefined
      ? 'Several priors'
      : `Prior: ${priorText(titleOf(defs, 'prior', String(type)), options)}`;
  return (
    <svg
      className={styles.prior}
      data-bad={isBad || undefined}
      viewBox="0 0 13 10"
      role="img"
      aria-label={text}
    >
      <title>{text}</title>
      <path d="M1 9c3 0 3-8 5.5-8S9 9 12 9" />
    </svg>
  );
}
