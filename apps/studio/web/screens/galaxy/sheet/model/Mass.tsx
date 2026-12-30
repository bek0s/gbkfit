import { componentName, componentsOf } from '@/entities/galaxy/components';
import { withMass } from '@/entities/galaxy/pieces';
import { titled, typesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import { PartsBlock } from '@/features/parts/PartsBlock';
import { asList } from '@/shared/lib/options';
import { AddMenu } from '@/shared/ui/sheet/AddMenu';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { massKey, useFolds } from './folds';
import { MassPiece } from './MassPiece';
import { PieceOptions, TypeRow } from './Member';
import { ParamRows } from './ParamRows';

// The mass of a galaxy: its gravity, what it moves, and its parts
export function Mass() {
  const { options } = useGalaxySheet();
  const mass = asList(options.mass);
  return (
    <PartsBlock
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
        <MassPiece key={i} index={i} item={item} />
      ))}
    </PartsBlock>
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

// Newton's gravity is that of a galaxy that says none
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
        <PieceOptions family="gravity" path={path} />
      </Rows>
    </ProblemField>
  );
}

// The components that the mass moves, once the library has described the galaxy: the
// others move as their own traits say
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
