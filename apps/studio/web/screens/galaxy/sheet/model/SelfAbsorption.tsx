import { lineList, lineName } from '@/entities/galaxy/components';
import type { PartInfo } from '@/entities/galaxy/parts';
import { isObject, type Options, type Path } from '@/entities/library/schema';
import { OnOffRow } from './Setting';
import { Traits } from './Traits';

// The self-absorption of a component of lines (see the library's LineOpacity): on or
// off, and on, the coefficients of its lines, traits as those of its density are, for
// the line without a name or for each that is named
export function SelfAbsorption({
  part,
  density,
  component,
  path,
}: {
  part: PartInfo;
  // The part of its density, whose types the coefficients take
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
