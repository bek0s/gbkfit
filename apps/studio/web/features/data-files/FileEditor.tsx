// A file read by Studio (e.g. the data of a dataset, or the image of a
// PSF), as lines of a row, a fact each: the file (or what else is read,
// e.g. one value), its array (of a file of several), and how it is read
// (e.g. 'σ'). Read only, the lines are text (FileSummary): each part is
// cut in its middle, so any length fits, and marked by its problems; a
// reading a row needs and has not is asked in its place (e.g. 'unit?').
// Editing, each fact is set where it is said, as quiet text that opens
// its menu (SourceButton: where it comes from, e.g. a file of the
// workspace or of this computer; ArrayButton: the array of the file;
// PlaneButton: the image, of an array of several), or a small control in
// the line (e.g. what the errors are).
import type { ReactNode } from 'react';
import { arrayLabel, imagesOf, kept } from '@/entities/dataset/arrays';
import type { DataArray } from '@/shared/api/contract';
import type { Severity } from '@/shared/lib/problems';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { MiddleCut } from '@/shared/ui/text/MiddleCut';
import styles from './FileEditor.module.css';
import type { FileSource } from './FileSources';

// What is read: the name of a file, with all its path on hover, or one value,
// its array, if it is one of several, and how it is read, if anything is said
// (or what is to be said); each part marked by the worst of its problems
export function FileSummary({
  name,
  title,
  array,
  fact,
  marks = {},
}: {
  name: string;
  title?: string;
  array?: string;
  fact?: string;
  marks?: { name?: Severity | null; array?: Severity | null; fact?: Severity | null };
}) {
  return (
    <span
      className={styles.summary}
      data-name={marks.name ?? undefined}
      data-array={marks.array ?? undefined}
      data-fact={marks.fact ?? undefined}
    >
      <MiddleCut text={name} title={title} className={styles.name} />
      {(array !== undefined || fact) && (
        <span className={styles.more}>
          {array !== undefined && <MiddleCut text={array} className={styles.array} />}
          {array !== undefined && fact && <span className={styles.separator}>·</span>}
          {fact && <span className={styles.fact}>{fact}</span>}
        </span>
      )}
    </span>
  );
}

// In the place of what is read, where nothing is
export const NothingRead = () => <span className={styles.none}>–</span>;

// The ways to give a file, each copying it into the project: of the
// workspace, or of this computer (entries of a menu)
export function sourceEntries(
  source: Pick<FileSource, 'fromWorkspace' | 'fromComputer'>,
): MenuEntry[] {
  return [
    {
      label: 'From workspace…',
      description: 'The project keeps a copy',
      onClick: source.fromWorkspace,
    },
    {
      label: 'From this computer…',
      description: 'Uploaded into the project',
      onClick: source.fromComputer,
    },
  ];
}

// The arrays of a file as entries of a menu, each with its shape, the one
// in use marked, one taken (e.g. the data, of the file of the data) not
// to be chosen; any other can be (what reads it says if it cannot be read
// there)
export function arrayEntries(
  arrays: DataArray[],
  current: DataArray | undefined,
  onChoose: (array: DataArray) => void,
  taken?: { array: DataArray; by: string },
): MenuEntry[] {
  return arrays.map((array) => {
    const isTaken = array.index === taken?.array.index;
    return {
      label: arrayLabel(array),
      description: isTaken ? `${shapeOf(array)} · ${taken!.by}` : shapeOf(array),
      current: array.index === current?.index,
      disabled: isTaken,
      onClick: () => onChoose(array),
    };
  });
}

// The shape of an array, as a menu says it (and how many images it has, of
// one of several)
function shapeOf(array: DataArray): string {
  const shape = kept(array).join(' × ') || 'one value';
  const images = imagesOf(array).length;
  return images > 0 ? `${shape} · ${images} planes` : shape;
}

// Where what a row reads comes from, as quiet text (a name of a file, cut
// in its middle, all its path on hover; or words, e.g. 'One value'; or,
// while nothing is given, '+ Add'), marked by its problems; its menu
// offers where else it can come from
export function SourceButton({
  file,
  text,
  label,
  entries,
  marked,
}: {
  // The file read, or what else is (none: nothing is given)
  file?: string;
  text?: string;
  // What the menu is (e.g. 'Where the errors come from')
  label: string;
  entries: MenuEntry[];
  marked?: Severity | null;
}) {
  return (
    <Menu
      label={label}
      width={300}
      entries={entries}
      target={
        <button
          type="button"
          className={styles.choice}
          data-words={file === undefined || undefined}
          data-severity={marked ?? undefined}
          title={file}
        >
          {file !== undefined ? (
            <MiddleCut text={file.split('/').pop()!} className={styles.choiceText} />
          ) : (
            <span className={styles.choiceText}>{text ?? '+ Add'}</span>
          )}
          {(file ?? text) !== undefined && <Caret />}
        </button>
      }
    />
  );
}

// The array of a file of several, as quiet text, marked by its
// problems; its menu has every array of the file (a field finds them, of
// many)
export function ArrayButton({
  arrays,
  current,
  label,
  taken,
  marked,
  onChoose,
}: {
  arrays: DataArray[];
  current: DataArray | undefined;
  // What the menu is (e.g. 'The array of the errors')
  label: string;
  taken?: { array: DataArray; by: string };
  marked?: Severity | null;
  onChoose: (array: DataArray) => void;
}) {
  return (
    <Menu
      label={label}
      width={300}
      entries={arrayEntries(arrays, current, onChoose, taken)}
      target={
        <button
          type="button"
          className={styles.choice}
          data-small
          data-severity={marked ?? undefined}
        >
          <MiddleCut
            text={current ? arrayLabel(current) : 'Choose'}
            className={styles.choiceText}
          />
          <Caret />
        </button>
      }
    />
  );
}

// The image of an array of several (see imagesOf; of an array of one,
// nothing), as the array of a file: its menu has every one by its name in
// the header, with its number
export function PlaneButton({
  array,
  plane,
  label,
  marked,
  onChoose,
}: {
  array: DataArray | undefined;
  // The one in use (none: to be chosen)
  plane: number | undefined;
  // What the menu is (e.g. 'The plane of the errors')
  label: string;
  marked?: Severity | null;
  onChoose: (plane: number) => void;
}) {
  const images = imagesOf(array);
  if (array === undefined || images.length === 0) return null;
  return (
    <Menu
      label={label}
      width={240}
      entries={images.map((label, i) => ({
        label,
        description: array.planes[i] && `plane ${i}`,
        current: i === plane,
        onClick: () => onChoose(i),
      }))}
      target={
        <button
          type="button"
          className={styles.choice}
          data-small
          data-severity={marked ?? undefined}
          title="Its plane, of an array of several"
        >
          <MiddleCut
            text={plane === undefined ? 'Plane?' : (images[plane] ?? String(plane))}
            className={styles.choiceText}
          />
          <Caret />
        </button>
      }
    />
  );
}

// What a row reads, as it is edited: a line of each fact
export const FileLines = ({ children }: { children: ReactNode }) => (
  <span className={styles.lines}>{children}</span>
);

// A line of a row: its facts, side by side, wrapping between them
export function FileLine({ children }: { children: ReactNode }) {
  return <span className={styles.line}>{children}</span>;
}

// A label and the control it names, never apart (e.g. '≠ 0' and what it
// marks; wide: it takes the rest of its line, e.g. a field of a unit),
// marked by the problems of what it sets
export function FilePair({
  label,
  marked,
  wide,
  children,
}: {
  label?: string;
  marked?: Severity | null;
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <span className={styles.pair} data-wide={wide || undefined} data-severity={marked ?? undefined}>
      {label && <FileText>{label}</FileText>}
      {children}
    </span>
  );
}

// Words in a line, e.g. a unit, or what is wrong with it
export const FileText = ({
  title,
  bad,
  children,
}: {
  title?: string;
  bad?: boolean;
  children: ReactNode;
}) => (
  <span className={styles.text} title={title} data-bad={bad || undefined}>
    {children}
  </span>
);
