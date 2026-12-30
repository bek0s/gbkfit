import { optionAbout, propertiesOf, type Schema } from '@/entities/library/schema';
import { ACCURACY_KEYS, givenCount, hasOption } from '@/entities/observation/observationOptions';
import { OptionRows } from '@/features/options/OptionRow';
import { withKey, type Options } from '@/shared/lib/options';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { Row, RowGroup } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { MatchingRows } from './MatchingRows';
import { PartPick, PartRows, type PartKind } from './Part';
import { TracerRows } from './TracerRows';

const NOISE: PartKind = {
  key: 'noise',
  title: 'Noise',
  what: 'noise model',
  folder: 'noise',
  none: 'No mock data',
};

// What an observation sees of the light, and the noise of its mock data; and, shown as
// asked, how its model is matched to data, and how accurately and fast it is made
export function LightSection({
  options,
  member,
  noise,
  onChange,
}: {
  options: Options;
  // The schema of its kind
  member: Schema;
  // The options of the shared noise model it names (see PartRows)
  noise: Options | null | undefined;
  onChange: (options: Options) => void;
}) {
  const set = (value: unknown) => onChange(withKey(options, 'noise', value));
  const accuracy = ACCURACY_KEYS.filter((key) => hasOption(member, key));
  return (
    <Section id="ob-light" title={hasOption(member, 'tracer') ? 'Light and noise' : 'Noise'}>
      {hasOption(member, 'tracer') && (
        <TracerRows options={options} member={member} onChange={onChange} />
      )}
      {hasOption(member, 'noise') && (
        <ProblemField path={['noise']} label="Noise">
          <Row
            label="Noise"
            about={optionAbout(propertiesOf(member).noise, 'noise')}
            control={<PartPick part={NOISE} value={options.noise} onChange={set} />}
          />
          {options.noise != null && (
            <RowGroup>
              <PartRows
                part={NOISE}
                path={['noise']}
                value={options.noise}
                shared={noise}
                onChange={set}
              />
            </RowGroup>
          )}
        </ProblemField>
      )}
      <MatchingRows options={options} member={member} onChange={onChange} />
      {accuracy.length > 0 && (
        <MoreRows
          id="ob-accuracy"
          title="Accuracy and speed"
          summary={countText(givenCount(options, accuracy))}
        >
          <OptionRows node={member} keys={accuracy} value={options} path={[]} onChange={onChange} />
        </MoreRows>
      )}
    </Section>
  );
}
