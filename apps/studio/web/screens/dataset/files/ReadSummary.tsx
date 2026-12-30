import { arrayLabel, imagesOf } from '@/entities/dataset/arrays';
import { FileSummary, NothingRead } from '@/features/data-files/FileEditor';
import type { Path } from '@/shared/lib/options';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import type { ReadFile } from './itemData';

// What a row reads, as text, where it is only read: its file, its array and its plane,
// where there are several, and how it is read. The file, or its array if that is shown,
// is marked by the problems of the path of the row, and how it is read by those of its
// option.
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
  // How it is read, and the path of the option that says it
  fact?: string;
  factPath?: Path;
  // In the place of that, while the option has a problem and says nothing: what the
  // header says, e.g. a unit that is not one, or else what is asked for, e.g. 'unit?'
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
