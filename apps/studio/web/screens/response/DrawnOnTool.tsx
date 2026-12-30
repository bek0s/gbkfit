import { useRef, useState } from 'react';
import { useProject } from '@/entities/project/queries';
import { significant } from '@/shared/lib/format';
import { IconButton } from '@/shared/ui/button/IconButton';
import { InputBox } from '@/shared/ui/field/Box';
import { useWheel } from '@/shared/ui/hooks/useWheel';
import { LinkIcon, UnlinkIcon } from '@/shared/ui/icons/icons';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { ToolMenu, ToolText } from '@/shared/ui/view/ToolBar';
import { GRID_WORDS, type DrawnOn, type GridSource, type GridStep } from './drawnOn';
import styles from './DrawnOnTool.module.css';
import { useObservationsWith } from './useObservationsWith';
import type { EditedResponse } from './useResponse';

const NONE: MenuEntry = { label: 'None in the project', disabled: true, onClick: () => {} };

// The tool of the picture that chooses the pixels or channels of the drawing. It shows the size of
// the pixels along x and y, or the width of the channels, which the user can change. A menu offers
// fine pixels, which show the shape of the response, and the pixels of an observation or a dataset,
// which show the response as a model draws it. Observations that use the response are first in the
// menu.
export function DrawnOnTool({
  response: { family, project, folder, name, on, setOn },
  used,
  unit,
}: {
  response: EditedResponse;
  // The size in the last drawing; null if there is no drawing yet
  used: GridStep;
  unit: string;
}) {
  const datasets = useProject(project).data?.names.datasets ?? [];
  const { users, others } = useObservationsWith(project, folder, name);
  const { size, parts } = GRID_WORDS[family];
  const [x, y] =
    on.source === 'typed'
      ? [on.x, on.y]
      : used === null
        ? ['', '']
        : [significant(used[0], 3), significant(used[1] ?? used[0], 3)];

  // x and y are linked if they are the same in the drawing. The user can link them or set them
  // apart, which holds until another entry of the menu is chosen.
  const [linked, setLinked] = useState<boolean | null>(null);
  const isLinked = linked ?? !(used?.length === 2 && used[0] !== used[1]);
  const type = (nextX: string, nextY: string) => {
    setLinked(isLinked);
    setOn({ source: 'typed', x: nextX, y: nextY });
  };
  const choose = (next: DrawnOn) => {
    setLinked(null);
    setOn(next);
  };

  const entriesOf = (source: GridSource['source'], names: string[]): MenuEntry[] =>
    names.length === 0
      ? [NONE]
      : names.map((each) => ({
          label: each,
          description: source === 'observation' && users.includes(each) ? 'Uses it' : undefined,
          current: on.source === source && on.name === each,
          onClick: () => choose({ source, name: each }),
        }));
  return (
    <>
      <ToolText className={styles.size}>
        {size}
        {family === 'psf' ? (
          <>
            <SizeField
              value={x}
              label={`${size}, x`}
              onChange={(next) => type(next, isLinked ? next : y)}
            />
            <IconButton
              label={
                isLinked
                  ? 'x and y are one: click to let them differ'
                  : 'x and y differ: click to keep them one'
              }
              pressed={isLinked}
              onClick={() => {
                if (!isLinked && x !== y) type(x, x);
                setLinked(!isLinked);
              }}
            >
              {isLinked ? <LinkIcon /> : <UnlinkIcon />}
            </IconButton>
            <SizeField
              value={y}
              label={`${size}, y`}
              onChange={(next) => type(isLinked ? next : x, next)}
            />
          </>
        ) : (
          <SizeField value={x} label={size} onChange={(next) => type(next, next)} />
        )}
        {unit}
      </ToolText>
      <ToolMenu
        side="end"
        label={`The ${parts} it is drawn on`}
        text={on.source === 'own' ? 'Fine' : on.source === 'typed' ? 'Typed' : on.name}
        entries={[
          {
            label: 'Fine',
            description: 'To see its shape',
            current: on.source === 'own',
            onClick: () => choose({ source: 'own' }),
          },
          {
            label: 'From an observation',
            entries: entriesOf('observation', [...users, ...others]),
          },
          { label: 'From a dataset', entries: entriesOf('dataset', datasets) },
        ]}
      />
    </>
  );
}

// A field for a size. The wheel and the arrow keys change the size by about 5% for each step,
// rounded to 3 significant digits.
function SizeField({
  value,
  label,
  onChange,
}: {
  value: string;
  label: string;
  onChange: (value: string) => void;
}) {
  const field = useRef<HTMLInputElement>(null);
  const step = (by: number) => {
    const now = Number(value);
    if (now > 0) onChange(String(Number((now * 10 ** (0.02 * by)).toPrecision(3))));
  };
  useWheel(field, (event) => step(event.deltaY < 0 ? 1 : -1));
  return (
    <InputBox
      ref={field}
      kind="number"
      value={value}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => onChange(event.currentTarget.value)}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
        event.preventDefault();
        step(event.key === 'ArrowUp' ? 1 : -1);
      }}
      inputMode="decimal"
      aria-label={label}
      title={`${label} (the wheel over it changes it)`}
    />
  );
}
