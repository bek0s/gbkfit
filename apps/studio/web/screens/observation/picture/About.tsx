import type { Placement } from '@/shared/api/contract';
import { readable } from '@/shared/lib/format';
import { BeforeError, Remark } from '@/shared/ui/view/FigureTitle';

// Why the picture is not of the observation as it is
export interface PictureNote {
  text: string;
  // Whether it is a mistake, not e.g. a drawing under way
  isBad: boolean;
}

// A fit that pairs an observation with a dataset
export interface Pair {
  setup: string;
  dataset: string;
}

// Beside the name of what the observation sees: how much of it there is, or why it is
// not of the observation as it is
export function AboutSeen({
  note,
  hasDrawing,
  size,
  pair,
}: {
  note: PictureNote | null;
  // Whether there is a drawing, if only the last
  hasDrawing: boolean;
  // In words
  size: string;
  // Of an observation on the data of a fit
  pair: Pair | null;
}) {
  if (note?.isBad && hasDrawing) return <BeforeError why={note.text} />;
  if (note)
    return (
      <Remark tone={note.isBad ? 'bad' : undefined} more={note.text}>
        {note.text}
      </Remark>
    );
  return (
    <span title={pair ? `The dataset that the fit ${pair.setup} pairs it with` : undefined}>
      {size && pair ? `${size} of ${pair.dataset}` : size}
    </span>
  );
}

// Beside the name of the galaxy: why it is not all in the observation, if it is not
export function AboutGalaxy({ placement }: { placement: Placement | null | undefined }) {
  const {
    is_in_field: isInField,
    is_in_channels: isInChannels,
    systemic_velocity: velocity = null,
  } = placement ?? {};
  const outside =
    isInField === false
      ? 'its centre is outside the field'
      : isInChannels === false && velocity !== null
        ? `its velocity, ${readable(velocity, 4)} km/s, is outside the channels`
        : null;
  return (
    <Remark tone={outside === null ? undefined : 'warn'}>
      {outside ?? 'before the observation'}
    </Remark>
  );
}
