import { componentName, componentsOf } from '@/entities/galaxy/components';
import { partsOfType } from '@/entities/galaxy/parts';
import { withComponentCopied, withoutPiece, withPieceNamed } from '@/entities/galaxy/pieces';
import type { Options } from '@/entities/library/schema';
import { Piece, PieceBody, PieceHead } from '@/shared/ui/sheet/Piece';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { ComponentBody } from './ComponentBody';
import { useFolds } from './folds';
import { PieceItems } from './Item';
import { componentWords, typeWords } from './words';

// The component that the views show alone, by its name (null: they show them all)
export interface Isolation {
  isolated: string | null;
  onIsolate: (name: string | null) => void;
}

// A component of a galaxy, a piece of its sheet
export function Component({
  index,
  component,
  isolated,
  onIsolate,
}: { index: number; component: Options } & Isolation) {
  const galaxy = useGalaxySheet();
  const { defs, types, draft, options, params, colours } = galaxy;
  const folds = useFolds();
  const components = componentsOf(options);
  const name = componentName(component, index);
  const path = ['components', index];
  const isOpen = folds.isOpen(name);
  const isAlone = isolated === name;

  // What refers to it by its name is renamed with it, e.g. the mass that follows it
  const rename = (to: string) => {
    if (components.some((other, i) => i !== index && other.name === to)) return;
    folds.rename(name, to);
    if (isAlone) onIsolate(to);
    draft.edit(({ options }) => withPieceNamed(options, defs, 'components', index, to));
  };
  const duplicate = () => {
    if (draft.value === undefined) return;
    const { change, name: copy, own } = withComponentCopied(draft.value, index, params);
    draft.edit(() => change);
    if (own !== component.name) folds.rename(name, own);
    folds.show(copy);
  };
  const remove = () => {
    if (isAlone) onIsolate(null);
    draft.edit(({ options }) => withoutPiece(options, 'components', index));
    folds.forget(name);
  };
  return (
    <Piece colour={colours.components[index]}>
      <ProblemField path={path} label={name}>
        <PieceHead
          kind="component"
          name={name}
          type={typeWords(defs, 'component', component.type)}
          about={componentWords(galaxy, component, partsOfType(defs, types, component.type))}
          open={isOpen}
          onFold={(line) => folds.toggle(name, line)}
          onRename={rename}
          menu={[
            ...(components.length > 1 || isAlone
              ? [
                  {
                    label: isAlone ? 'Show all in the views' : 'Show it alone in the views',
                    onClick: () => onIsolate(isAlone ? null : name),
                  },
                ]
              : []),
            { label: 'Duplicate', onClick: duplicate },
            { label: 'Remove', onClick: remove },
          ]}
          menuTitle="Rename, show alone, duplicate, remove"
        />
      </ProblemField>
      {isOpen && (
        <PieceItems piece={name}>
          <PieceBody>
            <ComponentBody component={component} path={path} />
          </PieceBody>
        </PieceItems>
      )}
    </Piece>
  );
}
