import { useCallback, type ReactNode } from 'react';
import { useRemembered } from '@/shared/lib/remember';
import { useSeverityWithin } from '../state/ProblemsProvider';
import { FoldScope } from './fold';
import styles from './Section.module.css';

// A section of a sheet that can be folded by a click on its title. The page remembers whether it is
// folded, by the id of the section. The section is a fold (see fold), so a problem inside can open
// it. While it is folded, its head shows the worst of the problems inside.
export function Section({
  id,
  title,
  note,
  actions,
  children,
}: {
  // The id of the element on the page and of the fold
  id: string;
  title: string;
  note?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  const [folded, setFolded] = useRemembered(`section:${id}`, false);
  const unfold = useCallback(() => setFolded(false), [setFolded]);
  const severity = useSeverityWithin(id);
  return (
    <section
      id={id}
      className={styles.section}
      data-folded={folded || undefined}
      data-severity={(folded && severity) || undefined}
    >
      <header className={styles.head}>
        <button
          type="button"
          className={styles.title}
          aria-expanded={!folded}
          onClick={() => setFolded(!folded)}
        >
          <span className={styles.chevron}>▶</span>
          <h2>{title}</h2>
        </button>
        {note && <span className={styles.note}>{note}</span>}
        {!folded && actions && <span className={styles.actions}>{actions}</span>}
      </header>
      <div className={styles.body} hidden={folded}>
        <FoldScope id={id} open={unfold}>
          {children}
        </FoldScope>
      </div>
    </section>
  );
}
