import type { Placement } from '@/shared/api/contract';
import { readable } from '@/shared/lib/format';
import { BeforeError, type PictureNote, Remark } from '@/shared/ui/view/FigureTitle';

// A fit that pairs an observation with a dataset
export interface FitPair {
  setup: string;
  dataset: string;
}

// The text beside the title of the observed map: its size, or a note, e.g. why the map is older
// than the observation
export function AboutSeen({
  note,
  hasDrawing,
  size,
  pair,
}: {
  note: PictureNote | null;
  // Whether there is a drawing, also if it is an older one
  hasDrawing: boolean;
  // The text for the size
  size: string;
  // The fit and the dataset that give the sampling; null if the observation has its own sampling
  pair: FitPair | null;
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

// The text beside the title of the galaxy. It warns if the galaxy is outside the field or the
// channels of the observation.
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
