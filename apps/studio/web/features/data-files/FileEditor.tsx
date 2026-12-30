// The files that a dataset or a PSF is read from, as rows of facts: the file, the array in the
// file, and how the array is read, e.g. as 'σ'.
//
// A row that is only read shows the facts as text (FileSummary). A missing fact is shown as a
// question, e.g. 'unit?'. In a row that is edited, each fact is a quiet text that opens a menu:
// SourceButton for the file, ArrayButton for the array, PlaneButton for the image of a stack.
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

// The name of a file or a value, its array, and how it is read. A long name is cut in its middle,
// and the tooltip has the whole path. Each fact is marked by the worst of its problems.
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

// Shown if nothing is read
export const NothingRead = () => <span className={styles.none}>–</span>;

// The entries of a menu that offers a file of the workspace or of this computer. Both copy the file
// into the project.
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

// The entries of a menu with the arrays of a file, each with its shape.
//
// current: The array in use, which is marked.
// taken: An array that is used for something else, e.g. for the data, and cannot be chosen.
//
// Any other array can be chosen. If it does not fit, the row that reads it says so.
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

// The shape of an array, with the number of its images if it has several
function shapeOf(array: DataArray): string {
  const shape = kept(array).join(' × ') || 'one value';
  const images = imagesOf(array).length;
  return images > 0 ? `${shape} · ${images} planes` : shape;
}

// The file that a row reads, or words such as 'One value' or '+ Add', marked by its problems. The
// menu offers other sources.
export function SourceButton({
  file,
  text,
  label,
  entries,
  marked,
}: {
  // The path of the file; undefined if the row reads no file
  file?: string;
  text?: string;
  // The accessible name of the menu, e.g. 'Where the errors come from'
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

// The array that a row reads, for a file with several arrays. The menu has every array of the file,
// with a search field if there are many.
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
  // The accessible name of the menu, e.g. 'The array of the errors'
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

// The image that a row reads, for an array with several images (see imagesOf). The menu has every
// image by its number and its name in the header. Nothing is shown for an array with one image.
export function PlaneButton({
  array,
  plane,
  label,
  marked,
  onChoose,
}: {
  array: DataArray | undefined;
  // The number of the image in use; undefined if the user must choose one
  plane: number | undefined;
  // The accessible name of the menu, e.g. 'The plane of the errors'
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

// The lines of a row that is edited
export const FileLines = ({ children }: { children: ReactNode }) => (
  <span className={styles.lines}>{children}</span>
);

// A line of facts, side by side, which wraps between them
export function FileLine({ children }: { children: ReactNode }) {
  return <span className={styles.line}>{children}</span>;
}

// A label and its control, which stay on the same line, e.g. '≠ 0' and the menu after it.
//
// marked: The severity of the problems of what the control sets.
// wide: Whether the control takes the rest of the line, e.g. the field of a unit.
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

// Words in a line, e.g. a unit or a problem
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
