// The properties of the data of a dataset, as GBKFIT reads them (from the
// arrays and their headers): of their grid (the dataset is on the pixels
// of the data of its first item), their shape, pixels, spectral axis and
// beam, and the axes it leaves out; and the unit and the noise of each
// item. (The header itself, as it is in the file: see HeaderView.)
import { Fragment } from 'react';
import { kept, keptAxes } from '@/entities/dataset/arrays';
import {
  isReading,
  NO_ARRAYS,
  restOf,
  slotName,
  spectrumOf,
  type Resolved,
} from '@/entities/dataset/dataset';
import type { ArrayInfo } from '@/shared/api/contract';
import { grouped, readable, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { Note } from '@/shared/ui/state/Note';
import styles from './Properties.module.css';
import { restText, useAxisChoices } from './Spectral';

// Of a dataset as it is given (see Resolved), after the title of its kind,
// if the sheet does not say it elsewhere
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
  // (what the values of the spectral axis are said to be, where its own
  // type does not say)
  const said = useAxisChoices('kind').find(
    ({ value }) => kind === 'cube' && value === draft.spectral.kind,
  );
  const conventions = useAxisChoices('convention');
  const array = items[0]?.array;
  if (array === undefined) return <Note>{isReading(resolved) ? 'Reading…' : '–'}</Note>;
  const leftOut = array.axes.filter((_, i) => array.shape[i] === 1);
  const [nx, ny, nz] = kept(array);
  const rest = kind === 'cube' && spectrumOf(array) ? restOf(draft.spectral) : null;
  const { step } = array;
  const channels = [
    keptAxes(array)[2] || 'no type',
    said?.title.toLowerCase(),
    rest && `velocities of ${restText(rest)}`,
    step?.length === 3 && `${significant(Math.abs(step[2]), 3)} km/s`,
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
        <dd>
          {step
            ? `${significant(Math.abs(step[0]), 3)}″ × ${significant(Math.abs(step[1]), 3)}″`
            : '–'}
        </dd>
        {nz !== undefined && (
          <>
            <dt>Channels</dt>
            <dd>{channels.filter(Boolean).join(', ')}</dd>
            {array.velocities && (
              <>
                <dt>Velocities</dt>
                <dd title="How the light of a channel is turned into a velocity: the convention of the data">
                  {rangeText(array.velocities)},{' '}
                  {conventions
                    .find(({ value }) => value === array.velocities?.convention)
                    ?.title.toLowerCase()}
                </dd>
              </>
            )}
          </>
        )}
        <dt>Beam</dt>
        <dd>{beamText(array.beam)}</dd>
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
        <Note>Left out: {leftOut.map((name) => name || 'no type').join(', ')} (length 1)</Note>
      )}
    </>
  );
}

// The velocities of the channels, from the lowest
function rangeText({ first, last }: NonNullable<ArrayInfo['velocities']>): string {
  return `${grouped(Math.min(first, last))} to ${grouped(Math.max(first, last))} km/s`;
}

function beamText(beam: ArrayInfo['beam']): string {
  if (!beam) return '–';
  const { bmaj, bmin, bpa } = beam;
  if (Array.isArray(bmaj))
    return `one per channel, ${significant(Math.min(...bmaj), 3)}″ to ${significant(Math.max(...bmaj), 3)}″`;
  return `${significant(bmaj, 3)}″ × ${significant(Number(bmin), 3)}″ at ${readable(Number(bpa), 3)}°`;
}
