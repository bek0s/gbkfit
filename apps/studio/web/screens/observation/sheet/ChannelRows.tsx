import { propertiesOf, resolve, type Defs, type Schema } from '@/entities/library/schema';
import { CHANNEL_KEYS, givenCount, objectAt } from '@/entities/observation/observationOptions';
import { useOptionsScope } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRow';
import { withKey, type Options } from '@/shared/lib/options';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { ProblemField } from '@/shared/ui/state/ProblemField';

// The spectral axis of a sampling: its channels, how many, how wide and where they
// are; and its other options, shown as asked
export function ChannelRows({
  options,
  member,
  onChange,
}: {
  options: Options;
  // The schema of its kind
  member: Schema;
  onChange: (options: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const axis = axisOf(propertiesOf(member).spectral, defs);
  const more = Object.keys(propertiesOf(axis)).filter((key) => !CHANNEL_KEYS.includes(key));
  const value = objectAt(options, 'spectral');
  const rows = {
    node: axis,
    value,
    path: ['spectral'],
    onChange: (next: Options) =>
      onChange(withKey(options, 'spectral', Object.keys(next).length > 0 ? next : undefined)),
  };
  return (
    <ProblemField path={['spectral']} label="Channels">
      <OptionRows {...rows} keys={CHANNEL_KEYS} />
      <MoreRows
        id="ob-channels-more"
        title="More of the channels"
        summary={countText(givenCount(value, more))}
      >
        <OptionRows {...rows} keys={more} />
      </MoreRows>
    </ProblemField>
  );
}

// The schema of the axis, of an option that need not be given
function axisOf(node: Schema, defs: Defs): Schema {
  const whole = resolve(node, defs);
  const forms = (whole.anyOf as Schema[] | undefined) ?? [];
  return forms.map((form) => resolve(form, defs)).find((form) => form.properties) ?? whole;
}
