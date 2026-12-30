import type { ReactNode } from 'react';
import { Button } from '@/shared/ui/button/Button';
import { Empty } from '@/shared/ui/state/Empty';
import { Note } from '@/shared/ui/state/Note';
import { useProblemList } from '@/shared/ui/state/ProblemsProvider';
import { Picture } from '@/shared/ui/view/Picture';
import styles from './NoPicture.module.css';

// Shown in place of the picture of an observation if there is none
export const NoPicture = ({ title, children }: { title: string; children?: ReactNode }) => (
  <Picture label="The galaxy as observed">
    <Empty title={title}>{children}</Empty>
  </Picture>
);

// Shown if an observation cannot be drawn. Each field with an error has a button that leads to the
// field. If there is no error, the text says why the observation has no sampling.
export function NothingToDraw({ unsampled }: { unsampled: string | null }) {
  const errors = useProblemList().filter(
    ({ problem, label }) => problem.severity === 'error' && label,
  );
  const fields = [...new Map(errors.map((each) => [each.label, each])).values()];
  return (
    <NoPicture title="Nothing to draw yet">
      {fields.length > 0 ? (
        <div className={styles.needs}>
          {fields.map(({ label, lead }) => (
            <Button key={label} bad onClick={lead}>
              {label}
            </Button>
          ))}
        </div>
      ) : (
        unsampled && <Note>{unsampled}</Note>
      )}
    </NoPicture>
  );
}
