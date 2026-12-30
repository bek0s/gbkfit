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

// The side of the picture in the line of an item in px
export const MARK = 26;

// An item of the data or the model of the recipe. Its line has a picture or the icon of its kind,
// its name, a text and its menu. It unfolds to what the fit has of the item. If the data and the
// model are fixed, a button that opens the piece takes the place of the menu.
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
  // The word for the item, e.g. 'galaxy'
  kind: string;
  name: string;
  // The piece of the project that the item is. Null if it is written in the fit itself.
  piece: string | null;
  type: ReactNode;
  picture?: ReactNode;
  // The path of the problems of the item, and that of others that it shows while it is folded
  path: (string | number)[];
  catches?: (string | number)[];
  menu: MenuEntry[];
  onRename?: (name: string) => void;
  // The names that the item cannot have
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

// The entry of the menu that replaces an item by another piece of the project. There is none if the
// project has no other piece.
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
