import { useState, type ReactNode } from 'react';
import { IconButton } from '../button/IconButton';
import { PanelSign } from '../icons/signs';
import { ErrorBoundary } from '../state/ErrorBoundary';
import styles from './Sheet.module.css';
import { useSheetSide } from './sheetSide';
import { Empty } from '../state/Empty';
import { Failure } from '../state/Note';
import { Picture } from '../view/Picture';

// The body of a screen that edits a block: its sheet, which holds its
// options, beside its picture, on the side that the user prefers. The two
// swap in the page, not only on the screen, so that the keyboard and readers
// of screens follow them. A button at the corner of the picture folds the
// sheet away. A picture that fails leaves the sheet, and its edits, as they
// are.
export function SheetLayout({ sheet, picture }: { sheet: ReactNode; picture: ReactNode }) {
  const side = useSheetSide();
  const [folded, setFolded] = useState(false);
  const beside = (
    <div className={styles.beside}>
      <IconButton
        className={styles.fold}
        label={folded ? 'Show the options' : 'Hide the options'}
        aria-expanded={!folded}
        onClick={() => setFolded(!folded)}
      >
        <PanelSign side={side} />
      </IconButton>
      <ErrorBoundary failed={(message) => <FailedPicture message={message} />}>
        {picture}
      </ErrorBoundary>
    </div>
  );
  return (
    <div className={styles.layout} data-side={side} data-folded={folded || undefined}>
      {side === 'left' ? (
        <>
          {sheet}
          {beside}
        </>
      ) : (
        <>
          {beside}
          {sheet}
        </>
      )}
    </div>
  );
}

const FailedPicture = ({ message }: { message: string }) => (
  <Picture label="The picture">
    <Empty>
      <Failure>The picture failed: {message}</Failure>
    </Empty>
  </Picture>
);

// A sheet: what it holds, which scrolls, between what stays at its head,
// e.g. its tabs, and at its foot, e.g. what is done with it
export const Sheet = ({
  label,
  head,
  foot,
  children,
}: {
  label: string;
  head?: ReactNode;
  foot?: ReactNode;
  children: ReactNode;
}) => (
  <aside className={styles.sheet} aria-label={label}>
    {head && <div className={styles.head}>{head}</div>}
    <div className={styles.body}>{children}</div>
    {foot && <div className={styles.foot}>{foot}</div>}
  </aside>
);
