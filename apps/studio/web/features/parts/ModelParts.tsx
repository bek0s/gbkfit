import type { ReactNode } from 'react';
import type { Path } from '@/shared/lib/options';
import { FoldAll } from '@/shared/ui/sheet/FoldAll';
import { Parts } from '@/shared/ui/sheet/Part';
import { PlainSection, SectionHead } from '@/shared/ui/sheet/PlainSection';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import type { OpenParts } from './useOpenParts';

// The list of the parts of a model that are of one kind, e.g. the components of a galaxy or the
// pieces of a lens. Its head has the number of parts, the button that folds or unfolds them all,
// and the button that adds a part.
export function ModelParts({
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
  // The word for one part, e.g. 'component'
  what: string;
  // The keys of the parts, as `open` knows them
  keys: string[];
  open: Pick<OpenParts, 'isOpen' | 'setAll'>;
  add: ReactNode;
  // The text shown if there are no parts
  none: string;
  // Rows about the whole list, shown above the parts
  over?: ReactNode;
  children: ReactNode;
}) {
  return (
    <PlainSection>
      <ProblemField path={path} label={title}>
        <SectionHead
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
        </SectionHead>
      </ProblemField>
      {over}
      {keys.length === 0 ? <Note small>{none}</Note> : <Parts>{children}</Parts>}
    </PlainSection>
  );
}
