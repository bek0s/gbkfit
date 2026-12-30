import { useState, type ReactNode } from 'react';
import { go } from '@/entities/location/place';
import type { BlockFolder } from '@/entities/project/blockKinds';
import { BLOCK_ICONS } from '@/features/blocks/blockIcons';
import { Button } from '@/shared/ui/button/Button';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Piece, PieceBody, PieceHead } from '@/shared/ui/sheet/Piece';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';
import { ModelRows } from './ModelRows';
import styles from './RecipePiece.module.css';

// The size of the picture on the line of a piece (px)
export const MARK = 26;

// A piece of the data or the model of the recipe: its line, with its picture or the
// sign of its kind, its name, what it is and its menu, which unfolds what the fit has
// of it. One that is only read has what opens it in the place of its menu.
export function RecipePiece({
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
  folder: BlockFolder;
  // What it is called, e.g. 'galaxy'
  kind: string;
  name: string;
  // The block of the project that it is; null: written in the fit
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
  const open = piece === null ? null : () => go({ kind: 'block', folder, name: piece });
  return (
    <Piece>
      <ProblemField path={path} catches={catches} label={label}>
        <PieceHead
          kind={kind}
          name={name}
          type={type}
          picture={<span className={styles.mark}>{picture ?? BLOCK_ICONS[folder]}</span>}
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
          <PieceBody pictured>{children}</PieceBody>
        </ModelRows>
      )}
    </Piece>
  );
}

// The entry of its menu that puts another block of the project in its place, if there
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
