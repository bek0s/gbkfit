import { ERROR_KINDS, type FileArray } from '@/entities/dataset/item';
import { withErrorValue, withFile, withPlane } from '@/entities/dataset/itemFiles';
import type { DatasetKind } from '@/entities/dataset/kinds';
import type { errorsMadeFrom } from '@/entities/dataset/preparation';
import { errorKindOf } from '@/entities/dataset/resolved';
import {
  FileLine,
  FilePair,
  FileSummary,
  FileText,
  SourceButton,
} from '@/features/data-files/FileEditor';
import { significant } from '@/shared/lib/format';
import type { Path } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { Button } from '@/shared/ui/button/Button';
import { NumberField } from '@/shared/ui/field/NumberInput';
import { Segments } from '@/shared/ui/field/Segments';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import {
  companionEntries,
  CompanionLines,
  originLabel,
  type CompanionProps,
} from './CompanionLines';
import type { ItemRowProps } from './DatasetItemRows';
import { FileRow } from './FileRow';
import { dataOf, readFileOf } from './itemData';

// What the preparation of a dataset makes its errors from; null: it does not
type MadeFrom = ReturnType<typeof errorsMadeFrom>;

const MADE_FROM = {
  noise: 'From the noise of each channel',
  added: 'The noise added',
};

// The errors of the data of an item: a file, one value for all of them, or, of a cube,
// made from its noise as it is prepared
export function ErrorsRow({
  project,
  itemKey,
  mapName,
  item,
  arrays,
  kind,
  made,
  onMade,
  onEdit,
}: ItemRowProps & {
  // That of the dataset
  kind: DatasetKind;
  made: MadeFrom;
  // Makes them from the noise, or not
  onMade?: (isFromNoise: boolean) => void;
}) {
  const path = [itemKey, 'error'];
  const data = dataOf(item, arrays);
  const file = readFileOf('error', item, arrays);
  const value = item.errorValue;
  const errorKind = errorKindOf(item, arrays);
  const unit = unitText(data.array?.unit);
  const rms = data.array?.rms ?? null;
  const setFile = (next: FileArray | undefined) => onEdit?.((now) => withFile(now, 'error', next));
  const setValue = (next: string) => onEdit?.((now) => withErrorValue(now, next));
  const remove = () => {
    if (made === 'noise' && onMade) return () => onMade(false);
    return onEdit && (file.chosen || value !== null) ? () => setFile(undefined) : undefined;
  };
  const fromNoise: MenuEntry[] = onMade
    ? [
        {
          label: MADE_FROM.noise,
          description: 'Made by Prepare',
          current: made === 'noise',
          onClick: () => {
            setFile(undefined);
            onMade(true);
          },
        },
      ]
    : [];
  const hint = kind === 'cube' ? 'e.g. the rms of a radio cube' : 'The same for every pixel';
  const oneValue: MenuEntry = {
    label: 'One value…',
    description: rms === null ? hint : `The header says ${significant(rms, 3)}`,
    current: value !== null,
    onClick: () => setValue(value ?? (rms === null ? '' : String(rms))),
  };
  return (
    <FileRow
      title="Errors"
      of={mapName}
      path={path}
      catches={[itemKey, 'error_kind']}
      project={project}
      onFile={onEdit && ((next) => setFile({ file: next }))}
      onRemove={remove()}
    >
      {(sources) => {
        const entries =
          sources === null
            ? []
            : companionEntries({
                file,
                data,
                sources,
                onFile: setFile,
                before: fromNoise,
                after: [oneValue],
              });
        if (value !== null)
          return sources === null ? (
            <ValueSummary path={path} value={value} unit={unit} />
          ) : (
            <ValueLines
              path={path}
              value={value}
              unit={unit}
              entries={entries}
              onChange={setValue}
            />
          );
        return (
          <ErrorLines
            name="errors"
            path={path}
            file={file}
            data={data}
            sources={sources}
            onFile={setFile}
            onPlane={(plane) => onEdit?.((now) => withPlane(now, arrays, 'error', plane))}
            entries={entries}
            source={made ? MADE_FROM[made] : undefined}
            reading={{
              path: [itemKey, 'error_kind'],
              fact: ERROR_KINDS.find((each) => each.kind === errorKind)?.title,
              asked: 'σ, σ² or 1/σ²?',
              control: (
                <Segments
                  size="small"
                  options={ERROR_KINDS.map(({ kind: each, title, text }) => ({
                    value: each,
                    label: title,
                    title: text,
                  }))}
                  value={errorKind}
                  label="What the errors are"
                  onChange={(next) => onEdit?.((now) => ({ ...now, errorKind: next }))}
                />
              ),
            }}
            unit={unit}
            onUnit={() => onEdit?.((now) => ({ ...now, unit: data.array?.unit ?? '' }))}
          />
        );
      }}
    </FileRow>
  );
}

// A file of errors, and what is said of its unit, which is that of the data
function ErrorLines({
  unit,
  onUnit,
  ...companion
}: CompanionProps & {
  // That of the data, in words
  unit: string;
  // Reads them in it, whatever their header says
  onUnit: () => void;
}) {
  const { found } = companion.file;
  const isUnread = found?.problems.some(
    ({ severity, path }) => severity === 'error' && path[0] === 'unit',
  );
  return (
    <CompanionLines
      {...companion}
      beside={
        unit &&
        found?.unit === null && (
          <FileText title={`Its header has no unit: read in that of the data, ${unit}`}>
            no unit
          </FileText>
        )
      }
    >
      {unit && isUnread && (
        <FileLine>
          <FilePair label="unit" marked="error">
            <FileText bad>{found?.unit}</FileText>
            <Button
              kind="link"
              onClick={onUnit}
              title={`Read them in the unit of the data, ${unit}, as their kind has it, whatever their header says`}
            >
              read as the data, {unit}
            </Button>
          </FilePair>
        </FileLine>
      )}
    </CompanionLines>
  );
}

// One error for all the values, typed in its line
function ValueLines({
  path,
  value,
  unit,
  entries,
  onChange,
}: {
  path: Path;
  value: string;
  unit: string;
  entries: MenuEntry[];
  onChange: (value: string) => void;
}) {
  const severity = useProblemsAt(path, true);
  return (
    <>
      <FileLine>
        <SourceButton text="One value" label={originLabel('errors')} entries={entries} />
      </FileLine>
      <FileLine>
        <FilePair marked={severity}>
          <NumberField
            value={value}
            valid={(each) => each >= 0}
            allowed="0 or more"
            label="The errors of every value"
            onChange={onChange}
          />
          {unit && <FileText>{unit}</FileText>}
        </FilePair>
      </FileLine>
    </>
  );
}

// The same, only read
function ValueSummary({ path, value, unit }: { path: Path; value: string; unit: string }) {
  const severity = useProblemsAt(path, true);
  return <FileSummary name={value || '–'} fact={unit} marks={{ name: severity }} />;
}
