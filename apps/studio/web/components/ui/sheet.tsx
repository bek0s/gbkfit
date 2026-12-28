// The body of a screen that edits a block: its sheet (its options) beside
// its picture (e.g. the viewer of a dataset; see ui/views), the sheet on
// the side the user prefers (Settings › Layout; the left by default), as
// wide on every screen (by the width of the window: see styles.css). The
// two swap in the page, not only on the screen, so that the keyboard (Tab)
// and readers of screens follow them. In a window too narrow for both, a
// button of the picture folds the sheet away (see SheetFold).
import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import { setPreference, usePreference } from '../../api/preferences';

export type SheetSide = 'left' | 'right';

const isSide = (value: unknown): value is SheetSide => value === 'left' || value === 'right';

// The side of the sheets, as the user prefers it
export function useSheetSide(): SheetSide {
  return usePreference('sheet-side', isSide, 'left');
}

export function setSheetSide(side: SheetSide): void {
  setPreference('sheet-side', side);
}

const Fold = createContext<{ folded: boolean; toggle: () => void } | null>(null);

export function SheetLayout({ sheet, picture, className }: { sheet: ReactNode; picture: ReactNode; className?: string }) {
  const side = useSheetSide();
  const [folded, setFolded] = useState(false);
  const fold = useMemo(() => ({ folded, toggle: () => setFolded((was) => !was) }), [folded]);
  return (
    <Fold.Provider value={fold}>
      <div className={['sheet-layout', className].filter(Boolean).join(' ')} data-side={side} data-folded={folded || undefined}>
        {side === 'left' ? (
          <>
            {sheet}
            {picture}
          </>
        ) : (
          <>
            {picture}
            {sheet}
          </>
        )}
      </div>
    </Fold.Provider>
  );
}

// A sheet: its content, which scrolls, between what stays at its head
// (e.g. its tabs) and at its foot (e.g. what is done with it)
export function Sheet({ label, head, foot, className, children }: { label: string; head?: ReactNode; foot?: ReactNode; className?: string; children: ReactNode }) {
  return (
    <aside className={['sheet', className].filter(Boolean).join(' ')} aria-label={label}>
      {head && <div className="sheet-head">{head}</div>}
      <div className="sheet-body">{children}</div>
      {foot && <div className="sheet-foot">{foot}</div>}
    </aside>
  );
}

// The button that folds the sheet away and back, in a narrow window
export function SheetFold() {
  const fold = useContext(Fold);
  if (fold === null) return null;
  const title = fold.folded ? 'Show the options' : 'Hide the options';
  return (
    <button type="button" className="tool-button sheet-fold" title={title} aria-label={title} aria-expanded={!fold.folded} onClick={fold.toggle}>
      <svg className="tool-sign" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M2.5 3h11v10h-11zM6.5 3v10" />
      </svg>
    </button>
  );
}
