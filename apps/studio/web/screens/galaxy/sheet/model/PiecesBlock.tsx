import type { ReactNode } from 'react';
import type { Path } from '@/entities/library/schema';
import { FoldAll } from '@/shared/ui/sheet/FoldAll';
import { Pieces } from '@/shared/ui/sheet/Piece';
import { SheetBlock, SheetHead } from '@/shared/ui/sheet/SheetBlock';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useFolds } from './folds';

// The components of a galaxy, or the parts of its mass, under a head with their
// number, what folds or unfolds them all, and what adds one
export function PiecesBlock({
  title,
  path,
  what,
  keys,
  add,
  none,
  over,
  children,
}: {
  title: string;
  path: Path;
  // What each is, e.g. 'component'
  what: string;
  // Of their folds (see folds.ts)
  keys: string[];
  add: ReactNode;
  // What it says while it has none
  none: string;
  // Rows of it all, over them
  over?: ReactNode;
  children: ReactNode;
}) {
  const folds = useFolds();
  return (
    <SheetBlock>
      <ProblemField path={path} label={title}>
        <SheetHead
          note={keys.length > 0 && keys.length}
          actions={
            <>
              <FoldAll
                what={what}
                canUnfold={!keys.every(folds.isOpen)}
                canFold={keys.some(folds.isOpen)}
                onUnfold={() => folds.setAll(keys, true)}
                onFold={() => folds.setAll(keys, false)}
              />
              {add}
            </>
          }
        >
          {title}
        </SheetHead>
      </ProblemField>
      {over}
      {keys.length === 0 ? <Note small>{none}</Note> : <Pieces>{children}</Pieces>}
    </SheetBlock>
  );
}
