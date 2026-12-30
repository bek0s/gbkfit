// The bands of images: a band is a name and its effective wavelength, at
// which dust of an extinction law dims the light in it. Each image of the
// project gives its own (in what its observation traces); a component
// that emits in some bands only names them, from those of the images.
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

// The bands of the images of a project, each name once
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

// The rows of the band of what an observation traces: its name, and its
// wavelength once it is named, that of the band of the name of another
// image if there is one, else the one that it had by its name before. One
// given by its name alone is of the section bands of a setup.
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
