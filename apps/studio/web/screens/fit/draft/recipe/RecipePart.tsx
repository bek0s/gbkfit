import { useState, type ReactNode } from 'react';
import { go } from '@/entities/location/pageLocation';
import type { ScreenFolder } from '@/entities/project/pieceKinds';
import { PIECE_ICONS } from '@/features/pieces/pieceIcons';
import { Button } from '@/shared/ui/button/Button';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Part, PartBody, PartHead } from '@/shared/ui/sheet/Part';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';
import { ModelRows } from './ModelRows';
import styles from './RecipePart.module.css';

// The size of the picture on the line of a piece (px)
export const MARK = 26;

// A piece of the data or the model of the recipe: its line, with its picture or the
// sign of its kind, its name, what it is and its menu, which unfolds what the fit has
// of it. One that is only read has what opens it in the place of its menu.
export function RecipePart({
  folder,
  kind,
  name,
  piece,
  type,
  picture,
  path,
  catches,
  menu,
  onRename,
  taken,
  children,
}: {
  folder: ScreenFolder;
  // What it is called, e.g. 'galaxy'
  kind: string;
  name: string;
  // The piece of the project that it is; null: written in the fit
  piece: string | null;
  type: ReactNode;
  picture?: ReactNode;
  // That of its problems, and of others that it takes while folded
  path: (string | number)[];
  catches?: (string | number)[];
  menu: MenuEntry[];
  onRename?: (name: string) => void;
  // The names that it cannot have
  taken?: string[];
  children: ReactNode;
}) {
  const { isFixed } = useRecipe();
  const [isOpen, setIsOpen] = useState(false);
  const label = `The ${kind} ${name}`;
  const open = piece === null ? null : () => go({ kind: 'piece', folder, name: piece });
  return (
    <Part>
      <ProblemField path={path} catches={catches} label={label}>
        <PartHead
          kind={kind}
          name={name}
          type={type}
          picture={<span className={styles.mark}>{picture ?? PIECE_ICONS[folder]}</span>}
          open={isOpen}
          onFold={() => setIsOpen(!isOpen)}
          onRename={isFixed ? undefined : onRename}
          taken={taken}
          eye={null}
          menu={
            isFixed ? [] : [...(open ? [{ label: `Open ${piece}`, onClick: open }] : []), ...menu]
          }
          menuTitle={label}
          end={
            isFixed &&
            open && (
              <Button kind="text" title={`Open ${piece}`} onClick={open}>
                Open
              </Button>
            )
          }
        />
      </ProblemField>
      {isOpen && (
        <ModelRows>
          <PartBody pictured>{children}</PartBody>
        </ModelRows>
      )}
    </Part>
  );
}

// The entry of its menu that puts another piece of the project in its place, if there
// is another
export function anotherOf(
  kind: string,
  all: string[],
  current: string | null,
  onChoose: (name: string) => void,
): MenuEntry[] {
  const others = all.filter((name) => name !== current);
  if (others.length === 0) return [];
  return [
    {
      label: `Another ${kind}`,
      entries: others.map((name) => ({ label: name, onClick: () => onChoose(name) })),
    },
  ];
}
