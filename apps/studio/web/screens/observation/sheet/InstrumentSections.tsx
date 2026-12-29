import { withKey, type Options } from '@/entities/library/schema';
import { objectAt } from '@/entities/observation/observationOptions';
import { EyeButton } from '@/shared/ui/button/EyeButton';
import { Row } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { SheetBlock } from '@/shared/ui/sheet/SheetBlock';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { PartPick, PartRows, type PartKind } from './Part';
import { beamText } from './widthText';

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

// The instrument of an observation: a section for each of the parts that its kind
// takes, with its width at its title, and an eye that hides it in the picture. A part
// that need not be said is a row alone while there is none.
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
  // The keys of the parts that its kind takes
  takes: string[];
  onChange: (options: Options) => void;
  // By the key of the part: the options of the shared one it names (see PartRows),
  // and its width in words
  shared: Partial<Record<string, Options | null>>;
  widths: Partial<Record<string, string | null>>;
  // Those of the project, whose beam can be the PSF
  datasets: string[];
  onCopyBeam: (dataset: string) => void;
  // The parts that the picture is without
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
        <SheetBlock key={key} id={`ob-${key}`}>
          <ProblemField path={path} label={title}>
            <Row heading label={title} control={pick} />
          </ProblemField>
        </SheetBlock>
      );
    const width = key === 'primary_beam' ? beamText(value) : widths[key];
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
