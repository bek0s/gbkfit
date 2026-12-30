// What a component emits in, its lines or its bands: names in the place of a box,
// each with what removes it, and what adds one.
import { useState, type ReactNode } from 'react';
import { lineList, lineName } from '@/entities/galaxy/components';
import { useLines } from '@/entities/library/queries';
import { useProjectBands } from '@/features/options/Bands';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { NameInput } from '@/shared/ui/field/NameInput';
import { Menu } from '@/shared/ui/overlay/Menu';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { Chip } from '@/shared/ui/text/Chip';
import styles from './Emission.module.css';

interface EmissionProps {
  // Names, or what is given of one by itself; a list, or one alone
  value: unknown;
  onChange: (value: unknown) => void;
}

// A list as its option holds it: left out where it has none, and one alone
const asGiven = (list: unknown[]) => (list.length < 2 ? list[0] : list);

// The lines: by default one at the velocity of the spectral axis, whatever it is;
// else lines of the catalogue, or of the configuration, which are kept as they are.
// The density gives the flux of the first, and a ratio to it that of each other.
export function EmissionLines({ value, onChange }: EmissionProps) {
  const catalogue = (useLines().data ?? []).map(({ name, rest }) => ({
    name,
    rest: `${significant(rest.value, 7)} ${unitText(rest.unit)}`,
  }));
  const lines = lineList(value);
  const names = lines.map(lineName);
  const restOf = (name: string) =>
    catalogue.find((line) => line.name === name)?.rest ?? 'A line of the configuration';
  return (
    <Names
      names={names}
      none="Any line"
      what="line"
      titleOf={(name, isFirst) =>
        `${restOf(name)} · ${isFirst ? 'its flux from the density' : 'a ratio of flux to the first'}`
      }
      onRemove={(i) => onChange(asGiven(lines.toSpliced(i, 1)))}
    >
      <Menu
        label="Add a line"
        width={260}
        entries={catalogue
          .filter(({ name }) => !names.includes(name))
          .map(({ name, rest }) => ({
            label: name,
            description: rest,
            onClick: () => onChange(asGiven([...lines, name])),
          }))}
        target={
          <AddButton title="Name a line of the catalogue (without one: the line of the data)" />
        }
      />
    </Names>
  );
}

// The bands of a continuum: every band by default; else those named, of the images
// of the project, or by a name typed, one of the section bands of a setup
export function Bands({ project, value, onChange }: EmissionProps & { project: string }) {
  const [isNaming, setIsNaming] = useState(false);
  const bands = lineList(value);
  const names = bands.map(lineName);
  const known = useProjectBands(project).filter(({ name }) => !names.includes(name));
  const add = (band: unknown) => onChange(asGiven([...bands, band]));
  const title = 'Name a band: one of the images of the project, or of a setup';
  return (
    <Names
      names={names}
      none="Every band"
      what="band"
      titleOf={(_, isFirst) =>
        isFirst ? 'Its flux from the density' : 'A ratio of flux to the first'
      }
      onRemove={(i) => onChange(asGiven(bands.toSpliced(i, 1)))}
    >
      {isNaming ? (
        <NameInput
          value=""
          onCommit={(name) => {
            setIsNaming(false);
            if (!names.includes(name)) add(known.find((band) => band.name === name) ?? name);
          }}
          onCancel={() => setIsNaming(false)}
        />
      ) : known.length === 0 ? (
        <AddButton title={title} onClick={() => setIsNaming(true)} />
      ) : (
        <Menu
          label="Add a band"
          width={260}
          // The box of a name that it opens takes the focus
          returnFocus={false}
          entries={[
            ...known.map((band) => ({
              label: band.name,
              description: band.wavelength,
              onClick: () => add(band),
            })),
            { line: true as const },
            { label: 'Another…', onClick: () => setIsNaming(true) },
          ]}
          target={<AddButton title={title} />}
        />
      )}
    </Names>
  );
}

function Names({
  names,
  none,
  titleOf,
  what,
  onRemove,
  children,
}: {
  names: string[];
  // What it says while it has none
  none: string;
  titleOf: (name: string, isFirst: boolean) => string;
  // What each is, e.g. 'line'
  what: string;
  onRemove: (i: number) => void;
  // What adds one
  children: ReactNode;
}) {
  return (
    <div className={styles.names}>
      {names.length === 0 && <span className={styles.none}>{none}</span>}
      {names.map((name, i) => (
        <Chip
          key={name}
          title={titleOf(name, i === 0)}
          onRemove={() => onRemove(i)}
          removeLabel={`Remove the ${what} ${name}`}
        >
          {name}
        </Chip>
      ))}
      {children}
    </div>
  );
}
