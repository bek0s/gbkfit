// The form of the edits that a preparation makes to the files of a dataset (see gbkfit.tasks.prep).
// In the order of the form, the edits are:
//
// - Crop the data to typed pixels and channels, or to the selection on the map and the spectrum.
// - Make errors from the noise of a cube, or from noise that is added.
// - Leave out values outside a range, outliers, and small regions of the remaining pixels.
// - Crop the data to the remaining pixels, and pad them.
//
// The original files stay in the project, and the dataset uses the prepared copies. A pixel that is
// left out of one moment map is left out of all maps.
import { Fragment, type ReactNode } from 'react';
import { kept } from '@/entities/dataset/arrays';
import { slotName, type ItemSlot } from '@/entities/dataset/kinds';
import {
  clampRange,
  keptValues,
  NO_VALUE_EDITS,
  typedRangeOf,
  type PrepEdits,
  type TypedRange,
  type ValueEdits,
} from '@/entities/dataset/prepEdits';
import { errorsMadeFrom } from '@/entities/dataset/preparation';
import { useMapsOfFiles } from '@/entities/dataset/queries';
import { planeToChoose, arraySourceOf, type Resolved } from '@/entities/dataset/resolved';
import { ofData, useView } from '@/entities/evaluation/queries';
import type { DataFileSource } from '@/shared/api/contract';
import { readable, significant } from '@/shared/lib/format';
import { extentOf } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { Button } from '@/shared/ui/button/Button';
import { BoxPair } from '@/shared/ui/field/Boxes';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { NumberField } from '@/shared/ui/field/NumberInput';
import { RangeSlider } from '@/shared/ui/field/RangeSlider';
import { Row } from '@/shared/ui/sheet/Row';
import styles from './Prepare.module.css';

export function PrepareForm({
  resolved,
  onEdits,
  onCropToSelection,
}: {
  resolved: Resolved;
  onEdits: (changed: Partial<PrepEdits>) => void;
  // Crops to the selection on the map and the spectrum; undefined if nothing is selected
  onCropToSelection?: () => void;
}) {
  const { kind, slots, draft, arrays } = resolved;
  const { edits } = draft;
  const ranges = useMapRanges(resolved);
  const first = slots
    .map((slot) => arrays[slot.key]?.found.data)
    .find((data) => data !== undefined);
  if (first === undefined) return null;
  const [nx, ny, nz] = kept(first);
  const setValues = (key: string, changed: Partial<ValueEdits>) =>
    onEdits({
      values: { ...edits.values, [key]: { ...(edits.values[key] ?? NO_VALUE_EDITS), ...changed } },
    });
  const item = draft.items[slots[0].key];
  // Errors are only made for data without errors. They come from the noise of a cube, or from noise
  // that is added, e.g. to a simulation without noise.
  const withoutErrors = item.files.error === undefined && item.errorValue === null;
  const cube = kind === 'cube' ? item.files.data : undefined;
  const valuesOf = (slot: ItemSlot) => (
    <ValueRows
      name={slotName(slot)}
      unit={unitText(arrays[slot.key]?.found.data?.unit)}
      edits={edits.values[slot.key] ?? NO_VALUE_EDITS}
      kept={keptValues(edits, slot.key)}
      noise={(kind === 'cube' && arrays[slot.key]?.found.data?.rms) || null}
      range={ranges[slot.key] ?? null}
      onChange={(changed) => setValues(slot.key, changed)}
    />
  );
  return (
    <>
      <div className={styles.part}>
        Crop
        <Button
          disabled={onCropToSelection === undefined}
          title={
            onCropToSelection
              ? 'Crop to the region (and the channels) selected'
              : 'Select a region on the map (or channels on the spectrum) first'
          }
          onClick={() => onCropToSelection?.()}
        >
          Crop to selection
        </Button>
      </div>
      <CropRow title="x" unit="px" range={edits.x} size={nx} onChange={(x) => onEdits({ x })} />
      <CropRow title="y" unit="px" range={edits.y} size={ny} onChange={(y) => onEdits({ y })} />
      {cube && (
        <CropRow
          title="Channels"
          sub={
            <ChannelSpan
              cube={arraySourceOf(item, arrays[slots[0].key], 'data', resolved.reading)}
              channels={typedRangeOf(edits.channels, nz) ?? [0, nz - 1]}
            />
          }
          range={edits.channels}
          size={nz}
          onChange={(channels) => onEdits({ channels })}
        />
      )}
      {kind !== 'moments' && withoutErrors && (
        <>
          <div className={styles.part}>Errors</div>
          {kind === 'cube' && (
            <div className={styles.check}>
              <Checkbox
                checked={errorsMadeFrom(resolved) === 'noise'}
                label="From the noise of each channel"
                title="The robust noise of the negative values of each channel of the whole cube, whatever is cropped or masked"
                onChange={(noise) => onEdits({ noise, ...(noise ? { added: '' } : {}) })}
              />
            </div>
          )}
          <Row
            label="Add noise of"
            unit={unitText(first.unit)}
            // With `settled`, the field of the seed appears only when the user leaves this field
            control={
              <NumberField
                value={edits.added}
                settled
                placeholder="none"
                label="Add Gaussian noise of this dispersion (e.g. to a simulation without noise); it is then the errors"
                onChange={(added) => onEdits({ added, ...(added.trim() ? { noise: false } : {}) })}
              />
            }
          />
          {edits.added.trim() !== '' && (
            <Row
              label="Seed"
              control={
                <NumberField
                  value={edits.seed}
                  placeholder="random"
                  label="The seed of the noise: the same noise from run to run"
                  onChange={(seed) => onEdits({ seed })}
                />
              }
            />
          )}
        </>
      )}
      <div className={styles.part}>Leave out</div>
      {kind !== 'moments' && valuesOf(slots[0])}
      <Row
        label="Regions kept"
        about="Of the pixels left, those connected form regions (connected-component labelling)"
        control={
          <NumberField
            value={edits.regions}
            placeholder="all"
            label="The number of regions kept, the largest first"
            onChange={(regions) => onEdits({ regions })}
          />
        }
      />
      <Row
        label="Smallest region"
        unit="px"
        control={
          <NumberField
            value={edits.pixels}
            placeholder="any"
            label="The least number of pixels of a region kept"
            onChange={(pixels) => onEdits({ pixels })}
          />
        }
      />
      <Row
        label="Share of the largest"
        control={
          <NumberField
            value={edits.ratio}
            placeholder="any"
            label="The least size of a region kept, as a fraction of the largest"
            onChange={(ratio) => onEdits({ ratio })}
          />
        }
      />
      {kind === 'moments' &&
        slots.map((slot) => (
          <Fragment key={slot.key}>
            <div className={styles.part}>{slotName(slot)}</div>
            {valuesOf(slot)}
          </Fragment>
        ))}
      <div className={styles.part}>Finish</div>
      <div className={styles.check}>
        <Checkbox
          checked={edits.minify}
          label="Crop to the pixels left"
          title="Crop the files to the box of the pixels left"
          onChange={(minify) => onEdits({ minify })}
        />
      </div>
      <Row
        label="Pad by"
        unit="px"
        control={
          <NumberField
            value={edits.pad}
            placeholder="0"
            label="Pad the files by this many empty pixels on each side"
            onChange={(pad) => onEdits({ pad })}
          />
        }
      />
    </>
  );
}

// The edits of the values of an item: the range of values to keep, with fields and a slider, and
// the threshold for outliers. The slider is in units of the noise if the header of a cube gives the
// noise. For a map, it covers the range of the values.
function ValueRows({
  name,
  unit,
  edits,
  kept: [low, high],
  noise,
  range,
  onChange,
}: {
  name: string;
  unit: string;
  edits: ValueEdits;
  kept: [number | null, number | null];
  noise: number | null;
  range: [number, number] | null;
  onChange: (changed: Partial<ValueEdits>) => void;
}) {
  return (
    <>
      <Row
        label="Values"
        unit={unit}
        about="Values out of this range are left out (blank: no limit); they show blank on the map"
        control={
          <BoxPair between={<span className={styles.to}>to</span>}>
            <NumberField
              value={edits.below}
              placeholder="−∞"
              label={`The least value kept of ${name}`}
              onChange={(below) => onChange({ below })}
            />
            <NumberField
              value={edits.above}
              placeholder="∞"
              label={`The greatest value kept of ${name}`}
              onChange={(above) => onChange({ above })}
            />
          </BoxPair>
        }
      />
      {noise !== null ? (
        <div className={styles.slider}>
          <RangeSlider
            min={-3}
            max={15}
            step={0.1}
            value={[low === null ? null : low / noise, high === null ? null : high / noise]}
            mark={0}
            format={(at) => `${readable(at, 2)}σ`}
            label="The values kept, in units of the noise of the header"
            onChange={({ low, high }) =>
              onChange({
                ...(low !== undefined && { below: typed(low, 3, noise) }),
                ...(high !== undefined && { above: typed(high, 3, noise) }),
              })
            }
          />
        </div>
      ) : (
        range && (
          <div className={styles.slider}>
            <RangeSlider
              min={range[0]}
              max={range[1]}
              step={Number(significant((range[1] - range[0]) / 200, 1)) || 1}
              value={[low, high]}
              format={(at) => readable(at, 3)}
              label={`The values kept of ${name}`}
              onChange={({ low, high }) =>
                onChange({
                  ...(low !== undefined && { below: typed(low, 4) }),
                  ...(high !== undefined && { above: typed(high, 4) }),
                })
              }
            />
          </div>
        )
      )}
      <Row
        label="Outliers"
        unit="σ"
        about="Sigma clipping: the values beyond this many standard deviations of them all, again among those kept, as prep repeats it"
        control={
          <NumberField
            value={edits.sigma}
            placeholder="none"
            label={`Outliers of ${name} beyond`}
            onChange={(sigma) => onChange({ sigma })}
          />
        }
      />
    </>
  );
}

// The text for an end of a range that was dragged, in the unit of the fields. `unit` is the size of
// the unit of the slider. The text is empty if the end is open.
function typed(at: number | null, digits: number, unit = 1): string {
  return at === null ? '' : significant(at * unit, digits);
}

// The row for a range of pixels or channels. The first and the last are both included, and count
// from 0. When the user leaves a field, the numbers become whole numbers within the axis.
function CropRow({
  title,
  unit,
  sub,
  range,
  size,
  onChange,
}: {
  title: string;
  unit?: string;
  sub?: ReactNode;
  range: TypedRange;
  size: number;
  onChange: (range: TypedRange) => void;
}) {
  const settle = () => {
    const within = clampRange(range, size);
    if (within.join() !== range.join()) onChange(within);
  };
  return (
    <Row
      label={title}
      unit={unit}
      note={sub}
      onBlur={settle}
      control={
        <BoxPair between={<span className={styles.to}>to</span>}>
          <NumberField
            value={range[0]}
            placeholder="0"
            label={`The first of ${title}`}
            onChange={(first) => onChange([first, range[1]])}
          />
          <NumberField
            value={range[1]}
            placeholder={String(size - 1)}
            label={`The last of ${title}`}
            onChange={(last) => onChange([range[0], last])}
          />
        </BoxPair>
      }
    />
  );
}

// The lowest and the highest value of a map; null if there are no two different values
function valueRange(values: Float32Array | undefined): [number, number] | null {
  const extent = extentOf(values ?? []);
  return extent && extent[0] < extent[1] ? extent : null;
}

// The range of the channels on the spectral axis, e.g. in km/s. The axis comes from the total
// spectrum of the cube, which the view of the cube also needs.
function ChannelSpan({ cube, channels }: { cube: DataFileSource; channels: [number, number] }) {
  const { data } = useView(ofData(cube), {
    view: 'spectra',
    item: null,
    kinds: ['data'],
    region: { kind: 'field' },
  });
  const axis = data?.answer.spectral_axis;
  const [a, b] = channels.map((channel) => axis?.values[channel]);
  if (a == null || b == null) return null;
  return (
    <>
      {readable(Math.min(a, b), 4)} to {readable(Math.max(a, b), 4)} {unitText(axis?.unit)}
    </>
  );
}

// The range of the values of each map, by the key of its item, for the sliders. A cube has no such
// range.
function useMapRanges({
  kind,
  slots,
  draft,
  arrays,
}: Resolved): Record<string, [number, number] | null> {
  const found = slots
    .map((slot) => slot.key)
    .filter((key) => arrays[key]?.found.data !== undefined);
  const keys =
    kind === 'cube'
      ? []
      : found.filter((key) => !planeToChoose(draft.items[key].files.data, arrays[key].found.data));
  const values = useMapsOfFiles(
    keys.map((key) => arraySourceOf(draft.items[key], arrays[key], 'data', null)),
  );
  return Object.fromEntries(keys.map((key, i) => [key, valueRange(values[i])]));
}
