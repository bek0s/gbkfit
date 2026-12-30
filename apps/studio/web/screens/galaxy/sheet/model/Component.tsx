import { componentName, componentsOf } from '@/entities/galaxy/components';
import { withComponentCopied, withoutPart, withPartNamed } from '@/entities/galaxy/modelParts';
import { partsOfType } from '@/entities/galaxy/parts';
import type { Options } from '@/shared/lib/options';
import { Part, PartBody, PartHead } from '@/shared/ui/sheet/Part';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { ComponentBody } from './ComponentBody';
import { useFolds } from './folds';
import { PartItems } from './PartItem';
import { componentWords, typeWords } from './words';

// The name of the component that the views show alone; null if they show all of them
export interface Isolation {
  isolated: string | null;
  onIsolate: (name: string | null) => void;
}

// A component of the galaxy, as a section of the sheet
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

  // References to the component are renamed too, e.g. in a mass that follows it
  const rename = (to: string) => {
    folds.rename(name, to);
    if (isAlone) onIsolate(to);
    draft.edit(({ options }) => withPartNamed(options, defs, 'components', index, to));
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
    draft.edit(({ options }) => withoutPart(options, 'components', index));
    folds.forget(name);
  };
  return (
    <Part colour={colours.components[index]}>
      <ProblemField path={path} label={name}>
        <PartHead
          kind="component"
          name={name}
          type={typeWords(defs, 'component', component.type)}
          about={componentWords(
            galaxy,
            component,
            draft.nodeRadii[index] ?? null,
            partsOfType(defs, types, component.type),
          )}
          open={isOpen}
          onFold={(line) => folds.toggle(name, line)}
          onRename={rename}
          taken={components.map(componentName).filter((_, i) => i !== index)}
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
        <PartItems part={name}>
          <PartBody>
            <ComponentBody component={component} path={path} />
          </PartBody>
        </PartItems>
      )}
    </Part>
  );
}
