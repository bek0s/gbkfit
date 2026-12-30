// What the library says of the observations of a recipe, in a few words.
import type { DataErrors, Sampling } from '@/shared/api/contract';
import { inSentence, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { channelsText } from '@/shared/lib/widthText';

// The pixels and their size, or the number of regions, and the channels, e.g.
// '44 × 44 px of 8″, 40 × 12 km/s'
export function gridText({
  field,
  channels,
  nregions,
}: Pick<Sampling, 'field' | 'channels' | 'nregions'>): string {
  const regions = nregions !== null && `${nregions} region${nregions === 1 ? '' : 's'}`;
  const pixels =
    field && `${field.nx} × ${field.ny} px of ${significant(field.pixel_scale[0], 3)}″`;
  return [regions || pixels, channels && channelsText(channels.nchannels, channels.width)]
    .filter(Boolean)
    .join(', ');
}

// Those of the dataset, or none: each value then counts with an error of 1 in its unit,
// of which the library warns at the dataset, unless the fit fits the noise (errors: of
// each data item of an observation)
export function dataErrorsText(errors: DataErrors[]): string {
  const textOf = ({ has_errors: isGiven, unit, is_unit_noise: isOne }: DataErrors) => {
    if (isGiven) return 'Of its dataset';
    return isOne
      ? `None: 1${unit === null ? '' : ` ${unitText(unit)}`} each`
      : 'None: its noise is fitted';
  };
  return errors.length === 1
    ? textOf(errors[0])
    : errors.map((each) => `${each.item}: ${inSentence(textOf(each))}`).join(', ');
}
