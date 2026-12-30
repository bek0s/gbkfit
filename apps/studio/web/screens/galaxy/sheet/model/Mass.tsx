import { componentName, componentsOf } from '@/entities/galaxy/components';
import { withMass } from '@/entities/galaxy/modelParts';
import { titled, typesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import { ModelParts } from '@/features/parts/ModelParts';
import { asList } from '@/shared/lib/options';
import { AddMenu } from '@/shared/ui/sheet/AddMenu';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { massKey, useFolds } from './folds';
import { MassPart } from './MassPart';
import { PartOptions, TypeRow } from './Member';
import { ParamRows } from './ParamRows';

// The mass of the galaxy: its gravity, the components that it moves, and its parts
export function Mass() {
  const { options } = useGalaxySheet();
  const mass = asList(options.mass);
  return (
    <ModelParts
      title="Mass"
      path={['mass']}
      what="part of the mass"
      keys={mass.map(({ name }) => massKey(String(name ?? '')))}
      open={useFolds()}
      add={<AddMass />}
      none="No mass yet"
      over={
        <>
          <Gravity />
          {mass.length > 0 && <Moved />}
        </>
      }
    >
      {mass.map((item, i) => (
        <MassPart key={i} index={i} item={item} />
      ))}
    </ModelParts>
  );
}

function AddMass() {
  const { draft, options, defs } = useGalaxySheet();
  const folds = useFolds();
  const add = (type: string) => {
    const { change, name } = withMass(options, defs, type);
    draft.edit(() => change);
    folds.show(massKey(name));
  };
  return (
    <AddMenu
      label="Add a part of the mass"
      width={320}
      entries={typesOf(defs, 'mass_component').map(({ value, label, description }) => ({
        label,
        description,
        onClick: () => add(value),
      }))}
    />
  );
}

// The type of the gravity of a galaxy that gives none
const NEWTON = 'newton';

function Gravity() {
  const { options, params, set } = useGalaxySheet();
  const path = ['gravity'];
  const { gravity } = options;
  const given = gravity ?? { type: NEWTON };
  return (
    <ProblemField path={path} label="Gravity">
      <Rows>
        <TypeRow
          family="gravity"
          value={given}
          onChange={(next) => set(path, next?.type === NEWTON ? undefined : next)}
          title="Gravity"
          about="The gravity of the mass (gravity)"
          label="The gravity of the galaxy"
        />
        <ParamRows params={ownedBy(params, path)} />
        <PartOptions family="gravity" path={path} />
      </Rows>
    </ProblemField>
  );
}

// The components that the mass moves. All other components move as their own traits say. The row
// appears once the library has described the galaxy.
function Moved() {
  const { draft, options, defs } = useGalaxySheet();
  const components = componentsOf(options);
  const moved = draft.movedByMass;
  if (moved === null || components.length === 0) return null;
  return (
    <Row
      label="Components it moves"
      about={`Those of the velocity “${titled(defs, 'vpt', 'mass').label}”, or that move by the Jeans equations or orbits: the others move as their own velocity says`}
      control={
        <Note inline>{moved.map((i) => componentName(components[i], i)).join(', ') || 'none'}</Note>
      }
    />
  );
}
