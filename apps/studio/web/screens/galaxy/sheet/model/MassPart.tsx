import { componentName, componentsOf } from '@/entities/galaxy/components';
import { followable, withoutPart, withPartNamed } from '@/entities/galaxy/modelParts';
import { unmoved } from '@/entities/galaxy/moves';
import { HEAD_OPTIONS, partsOfMass, referencesOf } from '@/entities/galaxy/parts';
import { formsOf, propertiesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import { paramText } from '@/entities/parameter/text';
import { MemberOptions } from '@/features/options/OptionRow';
import { MassScales } from '@/features/parameters/MassScales';
import { asList, startsWith, type Options } from '@/shared/lib/options';
import { Select } from '@/shared/ui/field/Select';
import { Part, PartBody, PartHead } from '@/shared/ui/sheet/Part';
import { Row } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { massKey, useFolds } from './folds';
import { ParamRows } from './ParamRows';
import { PartItem, PartItems } from './PartItem';
import { PartSetting } from './PartSetting';
import { BY_DEFAULT, massWords, optionsWords } from './words';

const FAMILY = 'mass_component';

// A part of the mass, as a section of the sheet: the component that it follows, its own parts, e.g.
// the profile of a halo, its parameters, and its other options
export function MassPart({ index, item }: { index: number; item: Options }) {
  const galaxy = useGalaxySheet();
  const { defs, draft, options, params, colours, masses, set } = galaxy;
  const folds = useFolds();
  const name = String(item.name ?? '');
  const key = massKey(name);
  const path = ['mass', index];
  const isOpen = folds.isOpen(key);
  const own = ownedBy(params, path);
  const follows = Object.entries(referencesOf(defs, FAMILY, item.type))
    .filter(([, what]) => what === 'components')
    .map(([option]) => option);
  const parts = partsOfMass(defs, item.type);
  const apart = [...HEAD_OPTIONS, ...follows, ...parts.map(({ option }) => option)];
  const { form } = formsOf(defs, FAMILY, item);
  const others = Object.keys({ ...propertiesOf(form), ...item }).filter(
    (option) => !apart.includes(option),
  );

  // References to the part are renamed too, e.g. in a halo that responds to it
  const rename = (to: string) => {
    folds.rename(key, massKey(to));
    draft.edit(({ options }) => withPartNamed(options, defs, 'mass', index, to));
  };
  const remove = () => {
    draft.edit(({ options }) => withoutPart(options, 'mass', index));
    folds.forget(key);
  };
  return (
    <Part colour={colours.mass[index]}>
      <ProblemField path={path} label={name}>
        <PartHead
          kind="part of the mass"
          name={name}
          type={massWords(defs, item, follows.map((option) => item[option]).find(isName))}
          about={own.map((param) => paramText(param, galaxy)).join(' · ')}
          open={isOpen}
          onFold={(line) => folds.toggle(key, line)}
          onRename={rename}
          taken={asList(options.mass).flatMap((other, i) =>
            i !== index && isName(other.name) ? [other.name] : [],
          )}
          menu={[{ label: 'Remove', onClick: remove }]}
          menuTitle="Rename, remove"
        />
      </ProblemField>
      {isOpen && (
        <PartItems part={key}>
          <PartBody>
            {follows.map((option) => (
              <FollowsRow key={option} item={item} index={index} option={option} />
            ))}
            {parts.map((part) => (
              <PartSetting key={part.option} part={part} path={[...path, part.option]} />
            ))}
            {/* The parameters of its own parts are shown under those parts */}
            <ParamRows
              params={own.filter(
                ({ owner }) => !parts.some(({ option }) => startsWith(owner, [...path, option])),
              )}
            />
            <MassScales scales={masses.filter(({ component }) => component === name)} />
            {others.length > 0 && (
              <PartItem
                id="options"
                title="More options"
                keys={others.join(' · ')}
                summary={optionsWords(defs, FAMILY, item, others).join(', ') || BY_DEFAULT}
              >
                <MemberOptions
                  family={FAMILY}
                  path={path}
                  value={item}
                  onChange={(next) => set(path, next, unmoved)}
                  apart={apart}
                />
              </PartItem>
            )}
          </PartBody>
        </PartItems>
      )}
    </Part>
  );
}

const isName = (value: unknown): value is string => typeof value === 'string';

// The component that a part of the mass follows. The menu has the components of a fitting kind, and
// the current one even if its kind does not fit.
function FollowsRow({ item, index, option }: { item: Options; index: number; option: string }) {
  const { options, set } = useGalaxySheet();
  const components = componentsOf(options);
  const kin = followable(components, item.type).map((component) =>
    componentName(component, components.indexOf(component)),
  );
  const followed = item[option];
  const choices = isName(followed) && !kin.includes(followed) ? [followed, ...kin] : kin;
  return (
    <Row
      label="Follows"
      about={option}
      control={
        choices.length > 0 ? (
          <Select
            label="The component it follows"
            value={isName(followed) ? followed : null}
            options={choices.map((choice) => ({ value: choice, label: choice }))}
            onChange={(choice) => set(['mass', index, option], choice)}
          />
        ) : (
          <Note inline>No component of its kind</Note>
        )
      }
    />
  );
}
