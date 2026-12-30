import { arrayLabel, imagesOf } from '@/entities/dataset/arrays';
import { FileSummary, NothingRead } from '@/features/data-files/FileEditor';
import type { Path } from '@/shared/lib/options';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import type { ReadFile } from './itemData';

// The line of a row that is only read. It has the file, the array and the plane if there are
// several, and the option that says how the file is read. The problems of the row mark the array,
// or the file if no array is shown. The problems of the option mark the option.
export function ReadSummary({
  path,
  file: { chosen, inFile, found },
  fact,
  factPath,
  headerFact,
  asked,
}: {
  path: Path;
  file: ReadFile;
  // The value of the option as text, and the path of the option
  fact?: string;
  factPath?: Path;
  // Shown if the option has a problem and no value: the value in the header, e.g. an invalid unit,
  // or otherwise a question, e.g. 'unit?'
  headerFact?: string;
  asked?: string;
}) {
  const ofFile = useProblemsAt(path, true);
  const ofFact = useProblemsAt(factPath ?? null);
  if (!chosen) return <NothingRead />;
  const isOfSeveral = inFile !== undefined && inFile.length > 1;
  const parts = [
    isOfSeveral && found && arrayLabel(found),
    chosen.plane !== undefined && imagesOf(found)[chosen.plane],
  ].filter(Boolean);
  const array = parts.length > 0 ? parts.join(' · ') : undefined;
  return (
    <FileSummary
      name={chosen.file.split('/').pop()!}
      title={chosen.file}
      array={array}
      fact={fact ?? (ofFact ? (headerFact ?? asked) : undefined)}
      marks={{ name: array === undefined ? ofFile : null, array: ofFile, fact: ofFact }}
    />
  );
}
