import { unmoved } from '@/entities/galaxy/moves';
import { startOfPart, type PartInfo } from '@/entities/galaxy/parts';
import { optionAbout } from '@/entities/library/schema';
import { OptionRows } from '@/features/options/OptionRow';
import { getAt, isObject, type Path } from '@/shared/lib/options';
import { OnOff } from '@/shared/ui/field/OnOff';
import { Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { PartMemberRows, TypeRow } from './Member';

// A part of a component with a single value, e.g. the extinction law of dust. If it has types,
// there is a row for the type and rows for the options of the type. Otherwise there is an on-off
// switch and rows for its options.
export function PartSetting({ part, path }: { part: PartInfo; path: Path }) {
  const { family, title, option } = part;
  const { options, set } = useGalaxySheet();
  if (family === null) return <OwnSetting part={part} path={path} />;
  return (
    <>
      <ProblemField path={path} label={title}>
        <TypeRow
          family={family}
          types={part.types}
          value={getAt(options, path)}
          onChange={(next) => set(path, next)}
          title={title}
          about={optionAbout(part, option)}
          none={part.optional ? 'None' : undefined}
        />
      </ProblemField>
      <PartMemberRows family={family} path={path} />
    </>
  );
}

function OwnSetting({ part, path }: { part: PartInfo; path: Path }) {
  const { defs, options, set } = useGalaxySheet();
  const value = getAt(options, path);
  const node = part.def === null ? undefined : defs[part.def];
  return (
    <>
      <OnOffRow part={part} path={path} />
      {node && isObject(value) && (
        <OptionRows
          node={node}
          path={path}
          value={value}
          onChange={(next) => set(path, next, unmoved)}
        />
      )}
    </>
  );
}

// The switch that adds or removes a part that has options and no type
export function OnOffRow({ part, path }: { part: PartInfo; path: Path }) {
  const { defs, options, set } = useGalaxySheet();
  return (
    <ProblemField path={path} label={part.title}>
      <Row
        label={part.title}
        about={optionAbout(part, part.option)}
        control={
          <OnOff
            label={part.title}
            description={part.description}
            on={isObject(getAt(options, path))}
            onChange={(on) => set(path, on ? startOfPart(defs, part) : undefined)}
          />
        }
      />
    </ProblemField>
  );
}
