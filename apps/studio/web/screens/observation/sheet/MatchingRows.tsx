import { propertiesOf, type Schema } from '@/entities/library/schema';
import { MATCHING_KEYS } from '@/entities/observation/sections';
import { OptionRow } from '@/features/options/OptionRow';
import { givenCount, objectAt, withKey, type Options } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { ProblemField } from '@/shared/ui/state/ProblemField';

// The option `offsets` has a switch for each offset that a fit can find
const OFFSETS = [
  {
    key: 'position',
    title: 'Fit a position offset',
    description: 'A shift of its frame on the sky, fitted ({name}_dx, {name}_dy).',
  },
  {
    key: 'velocity',
    title: 'Fit a velocity offset',
    description: 'A shift of its velocities, fitted ({name}_dv).',
  },
];

// The rows that say how the model is matched to the data of a fit. The unit is shown while the rows
// are folded.
export function MatchingRows({
  options,
  member,
  onChange,
}: {
  options: Options;
  // The schema of the kind of the observation
  member: Schema;
  onChange: (options: Options) => void;
}) {
  const properties = propertiesOf(member);
  const keys = MATCHING_KEYS.filter((key) => key in properties);
  if (keys.length === 0) return null;
  const others = givenCount(
    options,
    keys.filter((key) => key !== 'unit'),
  );
  const parts = [
    typeof options.unit === 'string' && `unit ${unitText(options.unit)}`,
    (others > 0 || typeof options.unit !== 'string') && countText(others),
  ];
  const offsets = objectAt(options, 'offsets');
  const setOffset = (key: string, value: unknown) => {
    const next = withKey(offsets, key, value);
    onChange(withKey(options, 'offsets', Object.keys(next).length > 0 ? next : undefined));
  };
  const canOffset = (key: string) => key !== 'velocity' || 'spectral' in properties;
  return (
    <MoreRows id="ob-matching" title="Matching the data" summary={parts.filter(Boolean).join(', ')}>
      {keys.map((key) =>
        key === 'offsets' ? (
          <ProblemField key={key} path={['offsets']} label="Offsets">
            {OFFSETS.filter((offset) => canOffset(offset.key)).map((offset) => (
              <OptionRow
                key={offset.key}
                name={offset.key}
                title={offset.title}
                node={{ type: 'boolean', default: false, description: offset.description }}
                value={offsets[offset.key]}
                path={['offsets', offset.key]}
                onChange={(value) => setOffset(offset.key, value)}
              />
            ))}
          </ProblemField>
        ) : (
          <OptionRow
            key={key}
            name={key}
            node={properties[key]}
            value={options[key]}
            path={[key]}
            onChange={(value) => onChange(withKey(options, key, value))}
          />
        ),
      )}
    </MoreRows>
  );
}
