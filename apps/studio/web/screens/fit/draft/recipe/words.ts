// Short texts of what the library says about the observations of a recipe
import type { DataErrors, Sampling } from '@/shared/api/contract';
import { inSentence, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { channelsText } from '@/shared/lib/widthText';

// The number of pixels and their size, or the number of regions, and the channels, e.g. '44 × 44 px
// of 8″, 40 × 12 km/s'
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

// Where the errors of the data come from, for each data item of an observation. They are those of
// the dataset, or there are none. Without errors, each value counts with an error of 1 in its unit,
// unless the fit fits the noise. The library warns about it at the dataset.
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
