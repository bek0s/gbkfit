// The lines or the bands that a component emits in, shown as names. Each name can be removed, and a
// button adds another.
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
  // A single line or band, or a list. Each is a name or an object of options.
  value: unknown;
  onChange: (value: unknown) => void;
}

// The list as the option stores it: absent if it is empty, and without the list if it has one entry
const asGiven = (list: unknown[]) => (list.length < 2 ? list[0] : list);

// The lines of a component. Without any there is one line, at the velocity of the spectral axis. A
// line comes from the catalogue, or is written out in the configuration and then kept as it is. The
// density gives the flux of the first line, and ratios to it give the other fluxes.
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

// The bands of a continuum. Without any, the component emits in every band. A band is one of the
// images of the project, or a name for a band that a setup defines.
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
          // The entry "Another…" opens a box for a name, and the box must keep the focus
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
  // The text shown while there are no names
  none: string;
  titleOf: (name: string, isFirst: boolean) => string;
  // The word for an entry, e.g. 'line'
  what: string;
  onRemove: (i: number) => void;
  // The button that adds an entry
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
