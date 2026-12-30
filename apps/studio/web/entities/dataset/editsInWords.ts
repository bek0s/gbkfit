import { presentSlots, type DatasetDraft } from './draft';
import { slotName, type KindInfo } from './kinds';
import { NO_VALUE_EDITS, type PrepEdits, type TypedRange } from './prepEdits';
import { restOf, type AxisChoice, type Spectral } from './spectralAxis';

// The edits of a draft as texts, one for each line, for the record of how the dataset was made.
// `kinds` are the kinds of spectral axes with their titles.
export function editsInWords(info: KindInfo, draft: DatasetDraft, kinds: AxisChoice[]): string[] {
  const { edits, spectral } = draft;
  return [
    ...cropInWords(edits),
    ...noiseInWords(edits),
    ...valuesInWords(info, draft),
    ...regionsInWords(edits),
    ...(edits.minify ? ['Cropped to the pixels left'] : []),
    ...(edits.pad ? [`Padded by ${edits.pad} pixels`] : []),
    ...axisInWords(spectral, kinds),
  ];
}

function cropInWords({ x, y, channels }: PrepEdits): string[] {
  const text = (name: string, [first, last]: TypedRange) =>
    first || last ? [`${name} ${first || '0'}–${last || 'end'}`] : [];
  const crops = [...text('x', x), ...text('y', y), ...text('channels', channels)];
  return crops.length > 0 ? [`Cropped to ${crops.join(', ')}`] : [];
}

function noiseInWords({ noise, added, seed }: PrepEdits): string[] {
  const ofSeed = seed.trim() ? ` (seed ${seed.trim()})` : '';
  return [
    ...(noise ? ['Errors from the noise of each channel'] : []),
    ...(added.trim() ? [`Added Gaussian noise of ${added.trim()}${ofSeed}, its errors`] : []),
  ];
}

function valuesInWords(info: KindInfo, draft: DatasetDraft): string[] {
  return presentSlots(info, draft).flatMap((slot) => {
    const { below, above, sigma } = draft.edits.values[slot.key] ?? NO_VALUE_EDITS;
    const values = info.kind === 'moments' ? `values of ${slotName(slot).toLowerCase()}` : 'values';
    return [
      ...(below || above ? [`Kept the ${values} from ${below || '−∞'} to ${above || '∞'}`] : []),
      ...(sigma ? [`Left out the ${values} beyond ${sigma}σ`] : []),
    ];
  });
}

function regionsInWords({ regions, pixels, ratio }: PrepEdits): string[] {
  const which = [
    ...(regions ? [`the ${regions} largest`] : []),
    ...(pixels ? [`of ${pixels} pixels or more`] : []),
    ...(ratio ? [`of ${ratio}× the largest or more`] : []),
  ];
  return which.length > 0 ? [`Kept the regions ${which.join(', ')}`] : [];
}

function axisInWords(spectral: Spectral, kinds: AxisChoice[]): string[] {
  const { convention, axisUnit, medium } = spectral;
  const rest = restOf(spectral);
  const kind = kinds.find(({ value }) => value === spectral.kind);
  return [
    ...(rest ? [`Velocities of the line at ${rest}`] : []),
    ...(convention ? [`Velocities read as ${convention}`] : []),
    ...(kind ? [`Spectral axis read as ${kind.title.toLowerCase()}`] : []),
    ...(axisUnit ? [`Spectral axis read in ${axisUnit}`] : []),
    ...(medium ? [`Optical velocities of wavelengths in ${medium}`] : []),
  ];
}
