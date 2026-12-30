import { useState, type ReactNode } from 'react';
import { IconButton } from '../button/IconButton';
import { PanelSign } from '../icons/signs';
import { ErrorBoundary } from '../state/ErrorBoundary';
import styles from './Sheet.module.css';
import { useSheetSide } from './sheetSide';
import { Empty } from '../state/Empty';
import { Failure } from '../state/Note';
import { Picture } from '../view/Picture';

// The body of a screen that edits a piece: the sheet with the options, and the picture beside it.
// The user can choose the side of the sheet. The order of the elements on the page changes with the
// side, so that the keyboard and screen readers follow the same order as the eye. A button in the
// corner of the picture hides the sheet. If the picture fails, the sheet and its edits stay as they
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

// The sheet itself. Its content scrolls between a fixed head, e.g. with tabs, and a fixed foot,
// e.g. with buttons.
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
