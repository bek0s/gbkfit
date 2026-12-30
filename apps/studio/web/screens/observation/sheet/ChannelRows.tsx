import { propertiesOf, resolveRef, type Defs, type Schema } from '@/entities/library/schema';
import { CHANNEL_KEYS } from '@/entities/observation/sections';
import { useOptionsScope } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRow';
import { givenCount, objectAt, withKey, type Options } from '@/shared/lib/options';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { ProblemField } from '@/shared/ui/state/ProblemField';

// The rows of the spectral axis: the number, the width and the position of the channels. The other
// options of the axis are folded.
export function ChannelRows({
  options,
  member,
  onChange,
}: {
  options: Options;
  // The schema of the kind of the observation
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

// The schema of the spectral axis. The option can also be null, so that its schema is a choice.
function axisOf(node: Schema, defs: Defs): Schema {
  const whole = resolveRef(node, defs);
  const forms = (whole.anyOf as Schema[] | undefined) ?? [];
  return forms.map((form) => resolveRef(form, defs)).find((form) => form.properties) ?? whole;
}
