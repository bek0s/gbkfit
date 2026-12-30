import { objectAt, withKey, type Options } from '@/shared/lib/options';
import { EyeButton } from '@/shared/ui/button/EyeButton';
import { PlainSection } from '@/shared/ui/sheet/PlainSection';
import { Row } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { PartPick, PartRows, type PartKind } from './SharedPart';
import { primaryBeamText } from './widthText';

const PARTS: PartKind[] = [
  {
    key: 'primary_beam',
    title: 'Primary beam',
    what: 'primary beam',
    folder: null,
    none: 'No attenuation',
  },
  {
    key: 'psf',
    title: 'PSF',
    what: 'PSF',
    folder: 'psfs',
    none: 'A perfect instrument',
    isNeeded: true,
  },
  {
    key: 'lsf',
    title: 'LSF',
    what: 'LSF',
    folder: 'lsfs',
    none: 'A perfect spectrograph',
    isNeeded: true,
  },
];

// The sections of the instrument, one for each part that the kind of the observation takes. A
// section has the width of the part at its title, and an eye that hides the part in the picture. An
// optional part that is not given has only a row.
export function InstrumentSections({
  options,
  takes,
  onChange,
  shared,
  widths,
  datasets,
  onCopyBeam,
  hidden,
  onHide,
}: {
  options: Options;
  // The keys of the parts that the kind of the observation takes
  takes: string[];
  onChange: (options: Options) => void;
  // By the key of a part: the options of the shared piece that it names (see PartRows), and the
  // text for its width
  shared: Partial<Record<string, Options | null>>;
  widths: Partial<Record<string, string | null>>;
  // The datasets of the project, whose beams can be copied as the PSF
  datasets: string[];
  onCopyBeam: (dataset: string) => void;
  // The parts that are hidden in the picture
  hidden: ReadonlySet<string>;
  onHide: (key: string) => void;
}) {
  const instrument = objectAt(options, 'instrument');
  const set = (key: string, value: unknown) => {
    const next = withKey(instrument, key, value);
    onChange(withKey(options, 'instrument', Object.keys(next).length > 0 ? next : undefined));
  };
  const beams = datasets.map((name) => ({ label: name, onClick: () => onCopyBeam(name) }));
  return PARTS.filter(({ key }) => takes.includes(key)).map((part) => {
    const { key, title } = part;
    const value = instrument[key];
    const path = ['instrument', key];
    const pick = (
      <PartPick
        part={part}
        value={value}
        beams={key === 'psf' ? beams : []}
        onChange={(next) => set(key, next)}
      />
    );
    if (value == null && !part.isNeeded)
      return (
        <PlainSection key={key} id={`ob-${key}`}>
          <ProblemField path={path} label={title}>
            <Row heading label={title} control={pick} />
          </ProblemField>
        </PlainSection>
      );
    const width = key === 'primary_beam' ? primaryBeamText(value) : widths[key];
    return (
      <Section
        key={key}
        id={`ob-${key}`}
        title={title}
        note={value == null ? part.none.toLowerCase() : width}
        actions={
          value != null && (
            <EyeButton
              what={`the ${title}`}
              isHidden={hidden.has(key)}
              onClick={() => onHide(key)}
            />
          )
        }
      >
        <ProblemField path={path} label={title}>
          <Row label="Shape" control={pick} />
          <PartRows
            part={part}
            path={path}
            value={value}
            shared={shared[key]}
            onChange={(next) => set(key, next)}
          />
        </ProblemField>
      </Section>
    );
  });
}
