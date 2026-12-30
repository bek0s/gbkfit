// The home of a project. It has the pieces that were opened last and the notes of the project, i.e.
// its README.md, beside the table of its fits. A project without fits has the four steps to the
// first one in place of the table.
import clsx from 'clsx';
import { useState } from 'react';
import { useNotes, useProject } from '@/entities/project/queries';
import { search } from '@/entities/location/search';
import type { ScreenFolder } from '@/entities/project/pieceKinds';
import { RECENT, withPieceForgotten } from '@/entities/location/memory';
import { changeMemory, useMemory } from '@/entities/location/memoryStore';
import { go, useProjectPath } from '@/entities/location/pageLocation';
import { PIECE_ICONS } from '@/features/pieces/pieceIcons';
import { useStart } from '@/features/pieces/NewPiece';
import { SaveButton } from '@/features/pieces/ScreenHead';
import { useSaveNotes } from '@/features/drafts/useSaveNotes';
import { UPDATE_FIRST, useOlder } from '@/features/projects/OlderProject';
import { FitTable } from '@/features/fits/FitTable';
import { useUnsaved } from '@/shared/lib/unsaved';
import { Button } from '@/shared/ui/button/Button';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Failure, Note } from '@/shared/ui/state/Note';
import { TableHeading } from '@/shared/ui/table/Table';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import styles from './Home.module.css';
import { RecentLine } from './RecentLine';

export function Home() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const fits = info?.names.setups ?? [];
  return (
    <ScreenFrame>
      <SheetLayout
        sheet={
          <Sheet label="The project">
            <div className={styles.sheet}>
              <Recent />
              <Notes project={project} />
            </div>
          </Sheet>
        }
        picture={
          <div className={styles.fits}>
            {fits.length > 0 ? (
              <>
                <TableHeading title="Fits" count={fits.length} className={styles.heading} />
                <FitTable project={project} fits={fits} />
              </>
            ) : (
              info && <Steps />
            )}
          </div>
        }
      />
    </ScreenFrame>
  );
}

// The four steps to a first fit. Each says whether it is done and has the button that does it. The
// first step that is not done stands out.
function Steps() {
  const start = useStart();
  const info = useProject(useProjectPath()).data;
  const has = (folder: ScreenFolder) => (info?.names[folder] ?? []).length > 0;
  const steps: { title: string; act: string; folder: ScreenFolder; done: boolean }[] = [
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
    <section className={styles.steps}>
      <h2>First fit</h2>
      <ol>
        {steps.map((step, i) => (
          <li key={step.title} data-done={step.done || undefined}>
            <span className={styles.number}>{step.done ? '✓' : i + 1}</span>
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

// The pieces that were opened last. Each can be taken off the list. The search has the others.
function Recent() {
  const project = useProjectPath();
  const pieces = (useMemory().pieces[project] ?? []).flatMap(({ screen, at }) =>
    screen.kind === 'piece' ? [{ screen, at }] : [],
  );
  return (
    <section className={styles.part}>
      <h2>Recent</h2>
      {pieces.length === 0 && <Note>None</Note>}
      {pieces.slice(0, RECENT).map(({ screen, at }) => (
        <RecentLine
          key={`${screen.folder}/${screen.name}`}
          icon={PIECE_ICONS[screen.folder]}
          name={screen.name}
          at={at}
          onOpen={() => go(screen)}
          onRemove={() => changeMemory((memory) => withPieceForgotten(memory, project, screen))}
        />
      ))}
      {pieces.length > RECENT && <RecentLine name="More…" onOpen={() => search('recent')} />}
    </section>
  );
}

function Notes({ project }: { project: string }) {
  const { data: notes, error } = useNotes(project);
  const older = useOlder();
  // The text as it is edited. Null if it is as saved.
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? notes?.text ?? '';
  const changed = text !== null && text !== notes?.text;
  useUnsaved(changed);
  const save = useSaveNotes(project, notes, changed);
  // After the save, the text is as saved, unless it was edited since
  const saveText = () =>
    save.mutate(shown, { onSuccess: () => setText((now) => (now === shown ? null : now)) });
  return (
    <section className={clsx(styles.part, styles.notes)}>
      <h2 title="Kept in README.md, in the folder of the project">Notes</h2>
      <textarea
        value={shown}
        placeholder="Write notes here…"
        aria-label="Notes"
        readOnly={notes === undefined}
        onChange={(event) => setText(event.target.value)}
      />
      {error && <Failure>{error.message}</Failure>}
      {save.error && <Failure>{save.error.message}</Failure>}
      {changed && (
        <div className={styles.noteActions}>
          <Button onClick={() => setText(null)}>Revert</Button>
          <SaveButton
            disabled={older}
            saving={save.isPending}
            title={older ? UPDATE_FIRST : undefined}
            onClick={saveText}
          />
        </div>
      )}
    </section>
  );
}
