import { withKey, type Options } from '@/shared/lib/options';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useScrub } from '@/shared/ui/field/useScrub';
import { PlainSection, SectionHead } from '@/shared/ui/sheet/PlainSection';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { LightPath } from './LightPath';

const SOURCE_NOTE =
  'The redshift of the source that the strengths of its pieces (e.g. an Einstein radius) are quoted for, but of those with their own\nDrag sideways to change it';

// The lens itself: the path of the light, its redshift, and that of the source that the
// strengths of its pieces are quoted for, as lens models quote them, e.g. an Einstein
// radius
export function LightPathSection({
  options,
  viewSource,
  onEdit,
}: {
  options: Options;
  // The redshift of the source that the picture is of; null: not known
  viewSource: number | null;
  onEdit: (change: (options: Options) => Options) => void;
}) {
  const numberAt = (key: string) => {
    const value = options[key];
    return typeof value === 'number' ? value : undefined;
  };
  const set = (key: string, value: number | undefined) => onEdit((now) => withKey(now, key, value));
  const redshift = numberAt('redshift');
  const source = numberAt('source_redshift');
  const scrubRedshift = useScrub(redshift, [0, 2], (value) => set('redshift', value));
  const scrubSource = useScrub(source, [0, 4], (value) => set('source_redshift', value));
  return (
    <PlainSection>
      <ProblemField path={[]} label="Lens">
        <SectionHead>Light path</SectionHead>
      </ProblemField>
      <LightPath lens={redshift} source={source ?? viewSource ?? undefined} />
      <Rows>
        <ProblemField path={['redshift']} label="Lens redshift">
          <Row
            label="Lens redshift"
            labelProps={scrubRedshift}
            control={
              <NumberInput
                value={options.redshift}
                label="The redshift of the lens"
                placeholder="needed"
                onChange={(value) => set('redshift', value)}
                onClear={() => set('redshift', undefined)}
              />
            }
          />
        </ProblemField>
        <ProblemField path={['source_redshift']} label="Source redshift">
          <Row
            label="Source redshift"
            labelProps={{ ...scrubSource, title: SOURCE_NOTE }}
            control={
              <NumberInput
                value={options.source_redshift}
                label="The source redshift of the lens"
                placeholder="none"
                onChange={(value) => set('source_redshift', value)}
                onClear={() => set('source_redshift', undefined)}
              />
            }
          />
        </ProblemField>
      </Rows>
    </PlainSection>
  );
}
