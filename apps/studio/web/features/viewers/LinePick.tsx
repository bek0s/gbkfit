// The menu that chooses the spectral line of the moment maps, for a cube with several lines.
// Moments over several lines would mix them.
import { lineShown } from '@/entities/dataset/moments';
import { Select } from '@/shared/ui/field/Select';
import styles from './LinePick.module.css';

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
    <span className={styles.pick}>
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
