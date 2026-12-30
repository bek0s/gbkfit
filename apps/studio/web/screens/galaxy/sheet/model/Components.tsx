import { componentName, componentsOf } from '@/entities/galaxy/components';
import { withComponent } from '@/entities/galaxy/modelParts';
import { titled } from '@/entities/library/schema';
import { ModelParts } from '@/features/parts/ModelParts';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { AddMenu } from '@/shared/ui/sheet/AddMenu';
import { Tag } from '@/shared/ui/text/Tag';
import { useGalaxySheet } from '../context';
import { Component, type Isolation } from './Component';
import { useFolds } from './folds';

// The components of the galaxy, and the button that adds one
export function Components(isolation: Isolation) {
  const components = componentsOf(useGalaxySheet().options);
  return (
    <ModelParts
      title="Components"
      path={['components']}
      what="component"
      keys={components.map(componentName)}
      open={useFolds()}
      add={<AddComponent />}
      none="No components yet"
    >
      {components.map((component, i) => (
        <Component key={i} index={i} component={component} {...isolation} />
      ))}
    </ModelParts>
  );
}

// The menu of the types of components, grouped by their light: lines, continuum or dust. Each group
// has its own colour (role-* in the palette).
function AddComponent() {
  const { draft, options, defs, types } = useGalaxySheet();
  const folds = useFolds();
  const add = (type: string) => {
    const { change, name, named } = withComponent(options, defs, type);
    draft.edit(() => change);
    for (const { from, to } of named) folds.rename(from, to);
    folds.show(name);
  };
  const roles = new Map(Object.values(types).map(({ role, role_title }) => [role, role_title]));
  const entries = [...roles].flatMap(([role, title]): MenuEntry[] => {
    const tone = `var(--role-${role})`;
    return [
      { section: title, tone },
      ...Object.entries(types)
        .filter(([, type]) => type.role === role)
        .map(([type, { shape_title }]) => ({
          label: shape_title,
          description: titled(defs, 'component', type).description,
          picture: <Tag tone={tone}>{title.toLowerCase()}</Tag>,
          onClick: () => add(type),
        })),
    ];
  });
  return <AddMenu label="Add a component" width={320} entries={entries} search="by-section" />;
}
