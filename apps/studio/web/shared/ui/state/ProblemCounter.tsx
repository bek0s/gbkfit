import { Button } from '../button/Button';
import { useRefused } from '../field/refused';
import { DropPanel } from '../overlay/DropPanel';
import styles from './ProblemCounter.module.css';
import { ProblemSign } from './ProblemSign';
import { useProblemList, useRegistry } from './ProblemsProvider';

// The count of the errors (the numbers typed that no field can take among
// them, see refused) and of the warnings, of a fixed width; a click lists
// them all, each leading to its field; warnings: those of the screen that
// are of no field (e.g. of its file)
export function ProblemCounter({ warnings: ofScreen = [] }: { warnings?: string[] }) {
  const { problems } = useRegistry();
  const others = ofScreen.map((message) => ({
    problem: { severity: 'warning' as const, message },
    place: '',
    lead: null,
  }));
  const refused = useRefused().map(({ label, message, element }) => ({
    problem: { severity: 'error' as const, message },
    place: label,
    lead: () => {
      element.current?.scrollIntoView({ block: 'center', behavior: 'smooth' });
      element.current?.focus({ preventScroll: true });
    },
  }));
  const list = [...refused, ...useProblemList(), ...others];
  const errors = refused.length + problems.filter((problem) => problem.severity === 'error').length;
  const warnings = list.length - errors;
  return (
    <DropPanel
      label="Errors and warnings"
      position="bottom-end"
      width={420}
      className={styles.list}
      target={
        <Button kind="bare" className={styles.counter} title="Errors and warnings">
          <span
            data-severity="error"
            data-none={errors === 0 || undefined}
            aria-label={`${errors} ${errors === 1 ? 'error' : 'errors'}`}
          >
            <ProblemSign severity="error" />
            {errors}
          </span>
          <span
            data-severity="warning"
            data-none={warnings === 0 || undefined}
            aria-label={`${warnings} ${warnings === 1 ? 'warning' : 'warnings'}`}
          >
            <ProblemSign severity="warning" />
            {warnings}
          </span>
        </Button>
      }
    >
      {(close) =>
        list.length === 0 ? (
          <p>No errors, no warnings</p>
        ) : (
          list.map(({ problem, place, lead }, i) => (
            <button
              key={i}
              type="button"
              className={styles.problem}
              data-severity={problem.severity}
              disabled={lead === null}
              onClick={() => {
                close();
                lead?.();
              }}
            >
              <ProblemSign severity={problem.severity} />
              <span className={styles.text}>
                {place && <span className={styles.place}>{place}</span>}
                {problem.message}
              </span>
            </button>
          ))
        )
      }
    </DropPanel>
  );
}
