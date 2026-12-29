import type { ReactNode } from 'react';
import type { Path } from '@/entities/library/schema';
import { FoldAll } from '@/shared/ui/sheet/FoldAll';
import { Pieces } from '@/shared/ui/sheet/Piece';
import { SheetBlock, SheetHead } from '@/shared/ui/sheet/SheetBlock';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import type { OpenParts } from './useOpenParts';

// The parts of a model of one kind, e.g. the components of a galaxy or the pieces of a
// lens, under a head with their number, what folds or unfolds them all, and what adds one
export function PartsBlock({
  title,
  path,
  what,
  keys,
  open,
  add,
  none,
  over,
  children,
}: {
  title: string;
  path: Path;
  // What each is, e.g. 'component'
  what: string;
  // Theirs in what is unfolded
  keys: string[];
  open: Pick<OpenParts, 'isOpen' | 'setAll'>;
  add: ReactNode;
  // What it says while it has none
  none: string;
  // Rows of it all, over them
  over?: ReactNode;
  children: ReactNode;
}) {
  return (
    <SheetBlock>
      <ProblemField path={path} label={title}>
        <SheetHead
          note={keys.length > 0 && keys.length}
          actions={
            <>
              <FoldAll
                what={what}
                canUnfold={!keys.every(open.isOpen)}
                canFold={keys.some(open.isOpen)}
                onUnfold={() => open.setAll(keys, true)}
                onFold={() => open.setAll(keys, false)}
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
