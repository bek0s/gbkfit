import type { ReactNode } from 'react';
import { propertiesOf, type Schema } from '@/entities/library/schema';
import { OWN_SECTIONS, PLACE_KEYS, samplingKeys } from '@/entities/observation/sections';
import { useOptionsScope } from '@/features/options/context';
import { FROM_DATA } from '@/features/options/option';
import { OptionRow, OptionRows } from '@/features/options/OptionRow';
import type { Sampling, SkyField } from '@/shared/api/contract';
import { readable } from '@/shared/lib/format';
import { givenCount, withKey, type Options } from '@/shared/lib/options';
import { velocityWidthText } from '@/shared/lib/widthText';
import { countText, MoreRows } from '@/shared/ui/sheet/MoreRows';
import { Section } from '@/shared/ui/sheet/Section';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ChannelRows } from './ChannelRows';
import { CopyDataset, type NamedDataset } from './CopyDataset';

// The number and the size of the pixels are shown first
const FIRST_KEYS = ['size', 'step'];

// The sections that say where an observation measures. Options that only some kinds have, e.g.
// those of a slit, are in sections of their own. The section of the sampling has the pixels and the
// channels, and folded rows for the position on the sky. Its title shows the field and the
// velocities. The menu that copies a dataset is at the section of the sampling, or at the first
// section if there is none.
export function SamplingSections({
  options,
  member,
  sampling,
  onChange,
  datasets,
  onCopy,
}: {
  options: Options;
  // The schema of the kind of the observation
  member: Schema;
  sampling: Sampling | undefined;
  onChange: (options: Options) => void;
  datasets: NamedDataset[];
  onCopy: (dataset: string) => void;
}) {
  const { fromData = [] } = useOptionsScope();
  const properties = propertiesOf(member);
  const all = samplingKeys(member);
  const own = OWN_SECTIONS.map(({ id, title, keys }) => ({
    id,
    title,
    keys: keys.filter((key) => all.includes(key)),
  })).filter(({ keys }) => keys.length > 0);
  const keys = all.filter((key) => !own.some((section) => section.keys.includes(key)));
  const first = FIRST_KEYS.filter((key) => keys.includes(key));
  const placed = keys.filter((key) => PLACE_KEYS.includes(key));
  const others = keys.filter((key) => !first.includes(key) && !placed.includes(key));
  const copy = (
    <CopyDataset
      datasets={datasets}
      onCopy={onCopy}
      onClear={() =>
        onChange(Object.fromEntries(Object.entries(options).filter(([key]) => !all.includes(key))))
      }
    />
  );
  const rows = { node: member, value: options, path: [], onChange };
  return (
    <>
      {own.map((section, i) => {
        const hasCopy = i === 0 && keys.length === 0;
        return (
          <Section
            key={section.id}
            id={`ob-${section.id}`}
            title={section.title}
            actions={hasCopy && copy}
          >
            {hasCopy ? (
              <CopyField>
                <OptionRows {...rows} keys={section.keys} />
              </CopyField>
            ) : (
              <OptionRows {...rows} keys={section.keys} />
            )}
          </Section>
        );
      })}
      {keys.length > 0 && (
        <Section
          id="ob-sampling"
          title="Sampling"
          note={samplingText(
            sampling,
            keys.some((key) => fromData.includes(key)),
          )}
          actions={copy}
        >
          <CopyField>
            {[...first, ...others].map((key) =>
              key === 'spectral' ? (
                <ChannelRows key={key} options={options} member={member} onChange={onChange} />
              ) : (
                <OptionRow
                  key={key}
                  name={key}
                  node={properties[key]}
                  value={options[key]}
                  path={[key]}
                  onChange={(value) => onChange(withKey(options, key, value))}
                />
              ),
            )}
            {placed.length > 0 && (
              <MoreRows
                id="ob-place"
                title="On the sky"
                summary={countText(givenCount(options, placed))}
              >
                <OptionRows {...rows} keys={placed} />
              </MoreRows>
            )}
          </CopyField>
        </Section>
      )}
    </>
  );
}

// The place for the problem of a dataset that cannot be copied, over the rows that it would fill
const CopyField = ({ children }: { children: ReactNode }) => (
  <ProblemField path={['sampling']} label="Sampling">
    {children}
  </ProblemField>
);

// The field and the velocities of a sampling, e.g. '684″, 200 to 656 km/s'. If the sampling comes
// from data, the text has the channels instead, because no row shows them.
function samplingText(sampling: Sampling | undefined, isFromData: boolean): string {
  const { field = null, channels = null } = sampling ?? {};
  const parts = isFromData
    ? [
        FROM_DATA.toLowerCase(),
        channels && `${channels.nchannels} channels of ${velocityWidthText(channels.width)}`,
      ]
    : [
        field && sizeText(field),
        channels && `${readable(channels.first, 4)} to ${readable(channels.last, 4)} km/s`,
      ];
  return parts.filter(Boolean).join(', ');
}

// The text for the size of a field, with one number if the field is a square
function sizeText({ width, height }: SkyField): string {
  const isSquare = Math.abs(width - height) < 1e-6 * width;
  return `${readable(width, 3)}″${isSquare ? '' : ` × ${readable(height, 3)}″`}`;
}
