import { lineList, lineName } from '@/entities/galaxy/components';
import type { PartInfo } from '@/entities/galaxy/parts';
import { isObject, type Options, type Path } from '@/shared/lib/options';
import { OnOffRow } from './PartSetting';
import { Traits } from './Traits';

// The self-absorption of a component with lines (see the library's LineOpacity). If it is on, each
// line has a coefficient, which is a trait with the same types as the density. Without named lines
// there is one coefficient.
export function SelfAbsorption({
  part,
  density,
  component,
  path,
}: {
  part: PartInfo;
  // The density of the component. The coefficients have the same types.
  density: PartInfo | undefined;
  component: Options;
  path: Path;
}) {
  const names = lineList(component.lines).map(lineName);
  const coefficients = (option: string, title: string): PartInfo => ({
    option,
    title,
    description:
      'The coefficient 1/S of the line (S its source function): density polar traits, which add up',
    family: 'rpt',
    def: null,
    many: true,
    optional: false,
    nullable: false,
    types: density?.types ?? null,
    directions: null,
    heights: null,
  });
  const lists =
    names.length === 0
      ? [{ base: path, part: coefficients('coefficients', 'Coefficients') }]
      : names.map((name) => ({
          base: [...path, 'coefficients'],
          part: coefficients(name, `Coefficients of ${name}`),
        }));
  return (
    <>
      <OnOffRow part={part} path={path} />
      {isObject(component[part.option]) &&
        lists.map((list) => (
          <Traits
            key={list.part.option}
            id={`${part.option}.${list.part.option}`}
            part={list.part}
            base={list.base}
          />
        ))}
    </>
  );
}
