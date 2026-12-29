// The line that moment maps are about, chosen among those of their cube:
// the moments of several at once would mix them.
import { ChoiceBox } from '@/shared/ui/field/fields';

// The line shown of those of a cube: that chosen, if it is one of them, or
// else the first (null: a cube of one line, or of lines not known, whose
// moments are of all its channels)
export function lineShown(lines: string[], chosen: string | null): string | null {
  if (lines.length < 2) return null;
  return chosen !== null && lines.includes(chosen) ? chosen : lines[0];
}

// The menu of the lines of a cube (nothing, if there are not several)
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
      <ChoiceBox
        label="The line the moments are about"
        text={shown}
        entries={lines.map((line) => ({
          label: line,
          current: line === shown,
          onClick: () => onChoose(line),
        }))}
      />
    </span>
  );
}
