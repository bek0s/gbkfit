// What the library says of the observations of a recipe, in a few words.
import { inSentence, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import type { SetupDescription } from './context';

// The sampling of an observation as the fit makes it: that of its data, if it has any
type Sampling = SetupDescription['observations'][number];

// The errors of the data of an observation as the fit counts them, of each item
type DataErrors = NonNullable<SetupDescription['errors'][number]>;

// The pixels and their size, or the number of regions, and the channels, e.g.
// '44 × 44 px of 8″, 40 × 12 km/s'
export function gridText({
  field,
  channels,
  nregions,
}: Pick<Sampling, 'field' | 'channels' | 'nregions'>): string {
  const regions = nregions !== null && `${nregions} region${nregions === 1 ? '' : 's'}`;
  const pixels =
    field && `${field.pixels[0]} × ${field.pixels[1]} px of ${significant(field.step[0], 3)}″`;
  return [
    regions || pixels,
    channels && `${channels.size} × ${significant(Math.abs(channels.step), 3)} km/s`,
  ]
    .filter(Boolean)
    .join(', ');
}

// Those of the dataset, or none: each value then counts with an error of 1 in its unit,
// of which the library warns at the dataset, unless the fit fits the noise
export function errorsText(errors: DataErrors): string {
  const textOf = ({ given, unit, unit_noise: isOne }: DataErrors[number]) => {
    if (given) return 'Of its dataset';
    return isOne
      ? `None: 1${unit === null ? '' : ` ${unitText(unit)}`} each`
      : 'None: its noise is fitted';
  };
  return errors.length === 1
    ? textOf(errors[0])
    : errors.map((each) => `${each.item}: ${inSentence(textOf(each))}`).join(', ');
}
