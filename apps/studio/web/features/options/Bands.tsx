// The bands of images. A band has a name and an effective wavelength, which the dimming by dust
// depends on. The observation of an image gives its band. A component that emits only in some bands
// names them, and the names come from the images of the project.
import { propertiesOf, resolveRef, type Schema } from '@/entities/library/schema';
import { useProjectPath } from '@/entities/location/pageLocation';
import { usePiecesOf } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { isObject } from '@/shared/lib/options';
import { TextInput } from '@/shared/ui/field/TextInput';
import { Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useOptionsScope } from './context';
import { OptionRow } from './OptionRow';

interface Band {
  name: string;
  wavelength: string;
}

// The bands of all images of a project, one for each name
export function useProjectBands(project: string): Band[] {
  const observations = useProject(project).data?.names.observations ?? [];
  const pieceOf = usePiecesOf(project, 'observations');
  const bands = new Map<string, Band>();
  for (const name of observations) {
    const tracer = pieceOf(name).content?.tracer;
    const band = isObject(tracer) ? tracer.band : null;
    if (
      isObject(band) &&
      typeof band.name === 'string' &&
      typeof band.wavelength === 'string' &&
      !bands.has(band.name)
    )
      bands.set(band.name, { name: band.name, wavelength: band.wavelength });
  }
  return [...bands.values()];
}

// The rows of the band of an image: its name and its wavelength.
//
// The row of the wavelength appears once the band has a name. If another image has a band of this
// name, its wavelength is used. A band that is given only by its name is defined in the section
// `bands` of a setup.
export function BandRows({
  node,
  value,
  path,
  onChange,
}: {
  node: Schema;
  value: unknown;
  path: (string | number)[];
  onChange: (value: unknown) => void;
}) {
  const ctx = useOptionsScope();
  const known = useProjectBands(useProjectPath());
  const form = ((node.anyOf ?? []) as Schema[])
    .map((n) => resolveRef(n, ctx.defs))
    .find((n) => n.properties);
  const band = isObject(value) ? value : null;
  const name = band ? String(band.name ?? '') : typeof value === 'string' ? value : '';
  const wavelength = form && propertiesOf(form).wavelength;
  return (
    <ProblemField path={path} label="Band">
      <Row
        label="Band"
        about="The filter of the image: dust of an extinction law dims it at its wavelength, and a component can have its own flux in it"
        control={
          <TextInput
            value={name}
            label="The name of its band"
            placeholder="not known"
            onChange={(text) =>
              onChange(
                text === ''
                  ? undefined
                  : (known.find((k) => k.name === text) ?? { ...band, name: text }),
              )
            }
          />
        }
      />
      {name !== '' && wavelength && (
        <OptionRow
          name="wavelength"
          node={wavelength}
          value={band?.wavelength}
          path={[...path, 'wavelength']}
          note={band ? undefined : 'of the bands of a setup'}
          onChange={(next) => onChange(next === undefined ? { name } : { name, wavelength: next })}
        />
      )}
    </ProblemField>
  );
}
