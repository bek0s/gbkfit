// The line that moment maps are about, chosen among those of their cube, if
// there are several: the moments of several at once would mix them.
import { lineShown } from '@/entities/dataset/moments';
import { Select } from '@/shared/ui/field/Select';

export function LinePick({
  lines,
  chosen,
  onChoose,
}: {
  lines: string[];
  chosen: string | null;
  onChoose: (line: string) => void;
}) {
  const shown = lineShown(lines, chosen);
  if (shown === null) return null;
  return (
    <span className="line-pick">
      Line
      <Select
        label="The line the moments are about"
        value={shown}
        options={lines.map((line) => ({ value: line, label: line }))}
        onChange={onChoose}
      />
    </span>
  );
}
