// The properties of the data of a dataset, as GBKFIT reads them from the arrays and their headers.
// The shape, the pixels, the spectral axis, the beam and the axes that are left out are those of
// the first item, because the dataset uses its pixels. The unit and the noise are shown for each
// item. HeaderView shows the header itself.
//
import { Fragment } from 'react';
import { kept, keptAxes } from '@/entities/dataset/arrays';
import { slotName } from '@/entities/dataset/kinds';
import { isReading, NO_ARRAYS, type Resolved } from '@/entities/dataset/resolved';
import { restOf, spectralQuantityOf } from '@/entities/dataset/spectralAxis';
import type { DataArray } from '@/shared/api/contract';
import { grouped, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { beamText, velocityWidthText, widthsText } from '@/shared/lib/widthText';
import { Note } from '@/shared/ui/state/Note';
import styles from './Properties.module.css';
import { restText, useAxisChoices } from './Spectral';

// `kindTitle` is the title of the kind of the dataset, for a sheet that does not show the kind
// elsewhere.
export function DataProperties({
  resolved,
  kindTitle,
}: {
  resolved: Resolved;
  kindTitle?: string | null;
}) {
  const { kind, slots, draft, arrays } = resolved;
  const items = slots.flatMap((slot) => {
    const array = (arrays[slot.key] ?? NO_ARRAYS).found.data;
    return array ? [{ title: slotName(slot), array }] : [];
  });
  // The kind of the spectral axis that the user chose, for a header whose type does not give the
  // kind
  const said = useAxisChoices('kind').find(
    ({ value }) => kind === 'cube' && value === draft.spectral.kind,
  );
  const conventions = useAxisChoices('convention');
  const array = items[0]?.array;
  if (array === undefined) return <Note>{isReading(resolved) ? 'Reading…' : '–'}</Note>;
  const leftOut = array.axes.filter((_, i) => array.shape[i] === 1);
  const [nx, ny, nz] = kept(array);
  const rest = kind === 'cube' && spectralQuantityOf(array) ? restOf(draft.spectral) : null;
  const { pixel_scale: scale, velocities } = array;
  const channels = [
    keptAxes(array).at(2)?.ctype || 'no type',
    said?.title.toLowerCase(),
    rest && `velocities of ${restText(rest)}`,
    velocities && velocityWidthText(velocities.width),
  ];
  return (
    <>
      <dl className={styles.facts}>
        {kindTitle && (
          <>
            <dt>Kind</dt>
            <dd>{kindTitle}</dd>
          </>
        )}
        <dt>Shape</dt>
        <dd>
          {nz === undefined ? `${kept(array).join(' × ')} px` : `${nx} × ${ny} px, ${nz} channels`}
        </dd>
        <dt>Pixel</dt>
        <dd>{scale ? widthsText(Math.abs(scale[0]), Math.abs(scale[1])) : '–'}</dd>
        {nz !== undefined && (
          <>
            <dt>Channels</dt>
            <dd>{channels.filter(Boolean).join(', ')}</dd>
            {velocities && (
              <>
                <dt>Velocities</dt>
                <dd title="How the light of a channel is turned into a velocity: the convention of the data">
                  {rangeText(velocities)},{' '}
                  {conventions
                    .find(({ value }) => value === velocities.convention)
                    ?.title.toLowerCase()}
                </dd>
              </>
            )}
          </>
        )}
        <dt>Beam</dt>
        <dd>{beamOf(array)}</dd>
        {items.map(({ title, array: of }) => (
          <Fragment key={title}>
            <dt>{kind === 'moments' ? title : 'Unit'}</dt>
            <dd>
              {unitText(of.unit) || 'no unit'}
              {of.rms !== null && `, noise ${significant(of.rms, 3)}`}
            </dd>
          </Fragment>
        ))}
      </dl>
      {leftOut.length > 0 && (
        <Note>
          Left out: {leftOut.map(({ ctype }) => ctype || 'no type').join(', ')} (length 1)
        </Note>
      )}
    </>
  );
}

// The range of the velocities of the channels, from the lowest velocity
function rangeText({ first, last }: NonNullable<DataArray['velocities']>): string {
  return `${grouped(Math.min(first, last))} to ${grouped(Math.max(first, last))} km/s`;
}

function beamOf({ beam, channel_beams: beams }: DataArray): string {
  if (beam) return beamText({ major: beam.bmaj, minor: beam.bmin, angle: beam.bpa });
  if (beams.length === 0) return '–';
  const sizes = beams.map(({ bmaj }) => bmaj);
  return `one per channel, ${significant(Math.min(...sizes), 3)}″ to ${significant(Math.max(...sizes), 3)}″`;
}
