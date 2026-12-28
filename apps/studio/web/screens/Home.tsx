// The home of the project: what was opened last and its notes (its
// README.md), beside the table of its fits. Until a fit has run, it leads
// to the first one in four steps: above the fits, or alone, while the
// project has nothing yet.
import { useState } from 'react';
import { useNotes, useProject, useSaveNotes } from '../api/queries';
import { when } from '../components/format';
import { Button } from '../components/ui/basics';
import { RemoveButton } from '../components/ui/overlays';
import { Sheet, SheetLayout } from '../components/ui/sheet';
import { TableHeading } from '../components/ui/table';
import { BLOCK_ICONS } from '../shell/blockIcons';
import { useStart } from '../shell/Making';
import { UPDATE_FIRST, useOlder } from '../shell/Notices';
import { RECENT } from '../shell/ProjectMenu';
import { useStudio } from '../studio';
import { useUnsaved } from './editing';
import { FitTable } from './fit/FitsOverview';

export function Home() {
  const { project } = useStudio();
  const info = useProject(project);
  const fits = info.data?.pieces.setups ?? [];
  if (project === null) return null;
  return (
    <section className="screen">
      {info.error && <p className="error screen-error">{info.error.message}</p>}
      {info.data && (
        <SheetLayout
          sheet={
            <Sheet label="The project" className="home-sheet">
              <Recent />
              <Notes project={project} />
            </Sheet>
          }
          picture={
            <div className="home-fits">
              {info.data.runs.length === 0 && <Steps />}
              {fits.length > 0 && (
                <>
                  <TableHeading title="Fits" count={fits.length} />
                  <FitTable project={project} fits={fits} />
                </>
              )}
            </div>
          }
        />
      )}
    </section>
  );
}

// The four steps to a first fit, each with whether it is done and what
// makes it: the first not done stands out
function Steps() {
  const { project, go } = useStudio();
  const start = useStart();
  const info = useProject(project).data;
  const has = (folder: string) => (info?.pieces[folder] ?? []).length > 0;
  // (the fit made last: to run)
  const times = Object.entries(info?.modified.setups ?? {}).sort(([, a], [, b]) => a.localeCompare(b));
  const fit = times.at(-1)?.[0];
  const steps = [
    { title: 'Data', act: 'New dataset', run: () => start('datasets'), done: has('datasets') },
    { title: 'How it was observed', act: 'New observation', run: () => start('observations'), done: has('observations') },
    { title: 'A model', act: 'New galaxy', run: () => start('galaxies'), done: has('galaxies') },
    { title: 'The fit', ...(fit === undefined ? { act: 'New fit', run: () => start('setups') } : { act: 'Open fit', run: () => go({ kind: 'block', folder: 'setups', name: fit }) }), done: false },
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
            <Button kind={i === next ? 'primary' : undefined} onClick={step.run}>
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
  const { visited, go, forgetVisit, search } = useStudio();
  const blocks = visited.flatMap(({ screen, at }) => (screen.kind === 'block' ? [{ screen, at }] : []));
  return (
    <section className="home-part">
      <h2>Recent</h2>
      {blocks.length === 0 && <p className="note">None</p>}
      {blocks.slice(0, RECENT).map(({ screen, at }) => (
        <div key={`${screen.folder}/${screen.name}`} className="ui-line ui-removable">
          <button type="button" onClick={() => go(screen)}>
            {BLOCK_ICONS[screen.folder]}
            <b>{screen.name}</b>
            <small>{when(at)}</small>
          </button>
          <RemoveButton label="Remove from Recent" onRemove={() => forgetVisit(screen)} />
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
  const notes = useNotes(useProject(project).data?.notes ? project : null);
  const save = useSaveNotes(project);
  const older = useOlder();
  // (the text as edited; null: as saved)
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? notes.data ?? '';
  const changed = text !== null && text !== (notes.data ?? '');
  useUnsaved(changed);
  // (as saved now, unless edited since)
  const saveText = () => save.mutate(shown, { onSuccess: () => setText((now) => (now === shown ? null : now)) });
  return (
    <section className="home-part home-notes">
      <h2 title="Kept in README.md, in the folder of the project">Notes</h2>
      <textarea value={shown} placeholder="Write notes here…" aria-label="Notes" onChange={(event) => setText(event.target.value)} />
      {save.error && <p className="error">{save.error.message}</p>}
      {changed && (
        <div className="home-notes-actions">
          <Button onClick={() => setText(null)}>Revert</Button>
          <Button kind="primary" disabled={save.isPending || older} title={older ? UPDATE_FIRST : undefined} onClick={saveText}>
            Save
          </Button>
        </div>
      )}
    </section>
  );
}
