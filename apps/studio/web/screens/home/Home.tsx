// The home of the project: what was opened last and its notes (its
// README.md), beside the table of its fits; while it has none, what leads
// to the first one, in four steps.
import { useState } from 'react';
import { RECENT } from '@/entities/project/projects';
import { useNotes, useProject, useSaveNotes } from '@/entities/project/queries';
import { search } from '@/entities/project/search';
import type { BlockFolder } from '@/entities/project/blockKinds';
import { withoutBlock } from '@/entities/project/memory';
import { changeMemory, useMemory } from '@/entities/project/memoryStore';
import { go, useProjectPath } from '@/entities/project/place';
import { BLOCK_ICONS } from '@/features/blocks/blockIcons';
import { useStart } from '@/features/blocks/NewBlock';
import { UPDATE_FIRST, useOlder } from '@/features/projects/OlderProject';
import { FitTable } from '@/screens/fit/FitsOverview';
import { when } from '@/shared/lib/format';
import { useUnsaved } from '@/shared/lib/unsaved';
import { Button } from '@/shared/ui/button/Button';
import { ItemRemoveButton } from '@/shared/ui/button/RemoveButton';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Failure, Note } from '@/shared/ui/state/Note';
import { TableHeading } from '@/shared/ui/table/Table';

export function Home() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const fits = info?.names.setups ?? [];
  return (
    <section className="screen">
      <SheetLayout
        sheet={
          <Sheet label="The project">
            <div className="home-sheet">
              <Recent />
              <Notes project={project} />
            </div>
          </Sheet>
        }
        picture={
          <div className="home-fits">
            {fits.length > 0 ? (
              <>
                <TableHeading title="Fits" count={fits.length} className="home-heading" />
                <FitTable project={project} fits={fits} />
              </>
            ) : (
              info && <Steps />
            )}
          </div>
        }
      />
    </section>
  );
}

// The four steps to a first fit, each with whether it is done and what
// makes it: the first not done stands out
function Steps() {
  const start = useStart();
  const info = useProject(useProjectPath()).data;
  const has = (folder: BlockFolder) => (info?.names[folder] ?? []).length > 0;
  const steps: { title: string; act: string; folder: BlockFolder; done: boolean }[] = [
    { title: 'Data', act: 'New dataset', folder: 'datasets', done: has('datasets') },
    {
      title: 'How it was observed',
      act: 'New observation',
      folder: 'observations',
      done: has('observations'),
    },
    { title: 'A model', act: 'New galaxy', folder: 'galaxies', done: has('galaxies') },
    { title: 'The fit', act: 'New fit', folder: 'setups', done: false },
  ];
  const next = steps.findIndex((step) => !step.done);
  return (
    <section className="home-first">
      <h2>First fit</h2>
      <ol>
        {steps.map((step, i) => (
          <li key={step.title} data-done={step.done || undefined}>
            <span>{step.done ? '✓' : i + 1}</span>
            <b>{step.title}</b>
            <Button kind={i === next ? 'primary' : undefined} onClick={() => start(step.folder)}>
              {step.act}
            </Button>
          </li>
        ))}
      </ol>
    </section>
  );
}

// The blocks opened last, each of which can be taken off; the search has
// the others
function Recent() {
  const project = useProjectPath();
  const blocks = (useMemory().blocks[project] ?? []).flatMap(({ screen, at }) =>
    screen.kind === 'block' ? [{ screen, at }] : [],
  );
  return (
    <section className="home-part">
      <h2>Recent</h2>
      {blocks.length === 0 && <Note>None</Note>}
      {blocks.slice(0, RECENT).map(({ screen, at }) => (
        <div key={`${screen.folder}/${screen.name}`} className="ui-line" data-removable>
          <button type="button" onClick={() => go(screen)}>
            {BLOCK_ICONS[screen.folder]}
            <b>{screen.name}</b>
            <small>{when(at)}</small>
          </button>
          <ItemRemoveButton
            label="Remove from Recent"
            onClick={() => changeMemory((memory) => withoutBlock(memory, project, screen))}
          />
        </div>
      ))}
      {blocks.length > RECENT && (
        <div className="ui-line">
          <button type="button" onClick={() => search('recent')}>
            More…
          </button>
        </div>
      )}
    </section>
  );
}

function Notes({ project }: { project: string }) {
  // (asked for only of a project that has them)
  const notes = useNotes(useProject(project).data?.has_notes ? project : null);
  const save = useSaveNotes(project);
  const older = useOlder();
  // (the text as edited; null: as saved)
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? notes.data ?? '';
  const changed = text !== null && text !== (notes.data ?? '');
  useUnsaved(changed);
  // (as saved now, unless edited since)
  const saveText = () =>
    save.mutate(shown, { onSuccess: () => setText((now) => (now === shown ? null : now)) });
  return (
    <section className="home-part home-notes">
      <h2 title="Kept in README.md, in the folder of the project">Notes</h2>
      <textarea
        value={shown}
        placeholder="Write notes here…"
        aria-label="Notes"
        onChange={(event) => setText(event.target.value)}
      />
      {save.error && <Failure>{save.error.message}</Failure>}
      {changed && (
        <div className="home-notes-actions">
          <Button onClick={() => setText(null)}>Revert</Button>
          <Button
            kind="primary"
            disabled={save.isPending || older}
            title={older ? UPDATE_FIRST : undefined}
            onClick={saveText}
          >
            Save
          </Button>
        </div>
      )}
    </section>
  );
}
