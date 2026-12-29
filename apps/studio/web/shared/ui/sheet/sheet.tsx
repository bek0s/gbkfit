// The body of a screen that edits a block: its sheet (its options) beside
// its picture (e.g. the viewer of a dataset; see ui/view/views), the
// sheet on the side the user prefers (Settings › Layout; the left by
// default), as wide on every screen (by the width of the window: see
// styles.css). The two swap in the page, not only on the screen, so
// that the keyboard (Tab) and readers of screens follow them. A button
// at the corner of the picture folds the sheet away. A picture that
// fails leaves the sheet, and its edits, as they are.
import { useState, type ReactNode } from 'react';
import { setPreference, usePreference } from '@/shared/api/preferences';
import { ErrorBoundary } from '../state/ErrorBoundary';
import { Picture } from '../view/views';

export type SheetSide = 'left' | 'right';

const isSide = (value: unknown): value is SheetSide => value === 'left' || value === 'right';

// The side of the sheets, as the user prefers it
export function useSheetSide(): SheetSide {
  return usePreference('sheet-side', isSide, 'left');
}

export function setSheetSide(side: SheetSide): void {
  setPreference('sheet-side', side);
}

export function SheetLayout({
  sheet,
  picture,
  className,
}: {
  sheet: ReactNode;
  picture: ReactNode;
  className?: string;
}) {
  const side = useSheetSide();
  const [folded, setFolded] = useState(false);
  const fold = folded ? 'Show the options' : 'Hide the options';
  const beside = (
    <div className="sheet-beside">
      <button
        type="button"
        className="tool-button sheet-fold"
        title={fold}
        aria-label={fold}
        aria-expanded={!folded}
        onClick={() => setFolded(!folded)}
      >
        <svg className="tool-sign" viewBox="0 0 16 16" aria-hidden="true">
          <path d={`M2.5 3h11v10h-11zM${side === 'left' ? 6.5 : 9.5} 3v10`} />
        </svg>
      </button>
      <ErrorBoundary failed={(message) => <FailedPicture message={message} />}>
        {picture}
      </ErrorBoundary>
    </div>
  );
  return (
    <div
      className={['sheet-layout', className].filter(Boolean).join(' ')}
      data-side={side}
      data-folded={folded || undefined}
    >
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

// In the place of a picture that failed: why
function FailedPicture({ message }: { message: string }) {
  return (
    <Picture label="The picture">
      <div className="board-empty">
        <p className="error">The picture failed: {message}</p>
      </div>
    </Picture>
  );
}

// A sheet: its content, which scrolls, between what stays at its head
// (e.g. its tabs) and at its foot (e.g. what is done with it)
export function Sheet({
  label,
  head,
  foot,
  className,
  children,
}: {
  label: string;
  head?: ReactNode;
  foot?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <aside className={['sheet', className].filter(Boolean).join(' ')} aria-label={label}>
      {head && <div className="sheet-head">{head}</div>}
      <div className="sheet-body">{children}</div>
      {foot && <div className="sheet-foot">{foot}</div>}
    </aside>
  );
}
