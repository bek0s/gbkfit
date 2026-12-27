// The home of the project: what it is and where it stands. A project shows
// the four steps to a first fit until one has run: alone, while it has
// nothing yet. One with something shows its map (its datasets, observations, fits, galaxies and lenses,
// and the links between them: data and models meet in the fits), what
// runs, the
// next steps (what its links say is missing), its runs, the blocks opened
// last, and its notes (its README.md).
import { useLayoutEffect, useRef, useState } from 'react';
import type { components } from '../api/schema';
import { useBlockPath, useJobs, useNotes, usePiece, useProject, useRenders, useSaveNotes, useSchema } from '../api/queries';
import { isObject, titleOf, type Defs } from '../components/schema';
import { Button } from '../components/ui/basics';
import { UPDATE_FIRST, useOlder } from '../shell/Notices';
import { projectName } from '../shell/ProjectMenu';
import { ScreenHead } from '../shell/ScreenHead';
import { kindOf } from '../shell/sections';
import { useStudio } from '../studio';
import { useUnsaved } from './editing';

type Link = components['schemas']['PieceLink'];

// The columns of the map, as the work is said: a model is fitted to data
// (with a fitter). The data are the observations (how an instrument sees
// the galaxies; the fits pair each with its dataset), the models the
// galaxies and the lenses in front of them, and the fits between them,
// where they meet.
const COLUMNS = [
  { folders: ['observations'], title: 'Data' },
  { folders: ['setups'], title: 'Fits' },
  { folders: ['galaxies', 'lenses'], title: 'Models' },
];

// What the head of Home makes, in the order of the work (PSFs, LSFs and
// noise models: from New in the bar, or the list of the observations)
const MAKE = [
  { folder: 'datasets', label: '+ Add data' },
  { folder: 'observations', label: '+ New observation' },
  { folder: 'galaxies', label: '+ New galaxy' },
];

// The links the map draws (of a source folder to a target folder); the
// others (e.g. of a fit to its fitter) are said on the boxes
const DRAWN = new Set(['setups>observations', 'setups>galaxies', 'setups>lenses']);

export function Home() {
  const { project, startAdding } = useStudio();
  const info = useProject(project);
  const names = (folder: string) => info.data?.pieces[folder] ?? [];
  // (a new project: no piece of any kind, e.g. no lens, nor notes)
  const empty = Object.values(info.data?.pieces ?? {}).every((list) => list.length === 0) && !info.data?.notes;
  // (the next thing to make, the button that stands out: the first of the
  // data, an observation and a galaxy that the project has none of)
  const next = MAKE.find(({ folder }) => names(folder).length === 0)?.folder ?? null;
  const counts = [
    [names('datasets').length, 'dataset', 'datasets'],
    [names('observations').length, 'observation', 'observations'],
    [names('galaxies').length, 'galaxy', 'galaxies'],
    // (lenses, of a project that has some)
    ...(names('lenses').length ? [[names('lenses').length, 'lens', 'lenses'] as const] : []),
    [names('setups').length, 'fit', 'fits'],
    [info.data?.runs.length ?? 0, 'run', 'runs'],
  ] as const;
  return (
    <section className="screen home-screen">
      <ScreenHead title={project === null ? '' : projectName(project)} note={<span className="home-counts">{counts.map(([n, one, many]) => `${n} ${n === 1 ? one : many}`).join(' · ')}</span>}>
        {MAKE.map(({ folder, label }) => (
          <Button key={folder} kind={folder === next ? 'primary' : undefined} onClick={() => startAdding(folder)}>
            {label}
          </Button>
        ))}
      </ScreenHead>
      {info.error && <p className="error screen-error">{info.error.message}</p>}
      {info.data && (empty ? <Start /> : <Overview />)}
    </section>
  );
}

// The four steps to a first fit, each with whether it is done and what
// makes it: the first not done stands out
function Steps() {
  const { project, startAdding, go } = useStudio();
  const info = useProject(project).data;
  const has = (folder: string) => (info?.pieces[folder] ?? []).length > 0;
  // (the fit made last: to run)
  const times = Object.entries(info?.modified.setups ?? {}).sort(([, a], [, b]) => a.localeCompare(b));
  const fit = times[times.length - 1]?.[0];
  const steps = [
    { title: 'Add your data', text: 'A cube or maps from FITS files: the Studio reads the header, finds the spectral axis and the beam, and keeps the originals.', act: 'Add data…', run: () => startAdding('datasets'), done: has('datasets') },
    { title: 'Say how it is seen', text: 'An observation of the data: its PSF and LSF (from the header, or made here), and its noise.', act: 'New observation…', run: () => startAdding('observations'), done: has('observations') },
    { title: 'Build a galaxy', text: 'Its components (disks, a bulge…), their density, their motions, and the mass that moves them.', act: 'New galaxy…', run: () => startAdding('galaxies'), done: has('galaxies') },
    { title: 'Fit it', text: 'A fit puts the galaxy and the observation together with a fitter: see the model beside the data, move its parameters, then run it.', ...(fit === undefined ? { act: 'New fit…', run: () => startAdding('setups') } : { act: 'Open the fit', run: () => go({ kind: 'block', folder: 'setups', name: fit }) }), done: false },
  ];
  const next = steps.findIndex((step) => !step.done);
  return (
    <div className="home-steps">
      {steps.map((step, i) => (
        <div key={step.title} className="home-step" data-done={step.done || undefined} title={step.text}>
          <span className="home-step-n">{step.done ? '✓' : i + 1}</span>
          <b>{step.title}</b>
          <span>{step.text}</span>
          <Button kind={i === next ? 'primary' : undefined} onClick={step.run}>
            {step.act}
          </Button>
        </div>
      ))}
    </div>
  );
}

// A project with nothing yet: the four steps alone
function Start() {
  return (
    <div className="home-start">
      <h2>A new project. Four steps to a first fit.</h2>
      <p>Each step makes one thing and links it to the last; take them in any order. The map of the project comes under them once there is something to show.</p>
      <Steps />
    </div>
  );
}

// A project with something: the four steps too, until a fit has run
function Overview() {
  const { project } = useStudio();
  const runs = useProject(project).data?.runs ?? [];
  return (
    <div className="home-grid">
      {runs.length === 0 && (
        <Panel title="Four steps to a first fit" className="home-first">
          <Steps />
        </Panel>
      )}
      <div className="home-main">
        <ProjectMap />
        <div className="home-row">
          <Runs />
          <Recent />
        </div>
      </div>
      <div className="home-side">
        <Now />
        <NextSteps />
        <Notes />
      </div>
    </div>
  );
}

function Panel({ title, note, children, className }: { title: string; note?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`card home-panel ${className ?? ''}`}>
      <div className="home-panel-head">
        <b>{title}</b>
        {note && <span>{note}</span>}
      </div>
      <div className="home-panel-body">{children}</div>
    </section>
  );
}

// The map of the project: the blocks of each folder in a column, and the
// links between them, ordered so that the links cross little; a block
// lights its links as it is hovered, and opens as it is clicked. The
// blocks with no link (e.g. a dataset in no fit) are chips at the foot of
// their column. The map scrolls inside its panel rather than
// squeeze: across a narrow window, and down a large project.
function ProjectMap() {
  const { project, go } = useStudio();
  const info = useProject(project);
  const links = (info.data?.links ?? []).filter((link) => DRAWN.has(`${link.source.folder}>${link.target.folder}`));
  const map = useRef<HTMLDivElement>(null);
  const [paths, setPaths] = useState<{ key: string; d: string; ends: [string, string] }[]>([]);
  const [size, setSize] = useState<[number, number]>([0, 0]);
  const [hovered, setHovered] = useState<string | null>(null);
  const id = (folder: string, name: string) => `${folder}/${name}`;
  const order = mapOrder(info.data?.pieces ?? {}, links);
  const linked = new Set(links.flatMap((link) => [id(link.source.folder, link.source.name), id(link.target.folder, link.target.name)]));
  const unpaired = unpairedOf(info.data?.pieces ?? {}, info.data?.links ?? []);
  // (the edges, drawn once the boxes are laid out, and again as they move)
  useLayoutEffect(() => {
    const element = map.current;
    if (!element) return;
    const draw = () => {
      const box = (key: string) => element.querySelector<HTMLElement>(`[data-node="${CSS.escape(key)}"]`);
      const where = (node: HTMLElement) => {
        let x = 0;
        let y = 0;
        let at: HTMLElement | null = node;
        while (at && at !== element) {
          x += at.offsetLeft;
          y += at.offsetTop;
          at = at.offsetParent as HTMLElement | null;
        }
        return { left: x, right: x + node.offsetWidth, middle: y + node.offsetHeight / 2 };
      };
      setSize([element.scrollWidth, element.scrollHeight]);
      setPaths(
        links.flatMap((link: Link) => {
          const source = box(id(link.source.folder, link.source.name));
          const target = box(id(link.target.folder, link.target.name));
          if (!source || !target) return [];
          // (drawn from the left column to the right one)
          const a = where(source);
          const b = where(target);
          const [from, to] = a.left < b.left ? [a, b] : [b, a];
          const dx = (to.left - from.right) / 2;
          return [
            {
              key: `${id(link.source.folder, link.source.name)}>${id(link.target.folder, link.target.name)}`,
              d: `M${from.right} ${from.middle} C${from.right + dx} ${from.middle} ${to.left - dx} ${to.middle} ${to.left} ${to.middle}`,
              ends: [id(link.source.folder, link.source.name), id(link.target.folder, link.target.name)] as [string, string],
            },
          ];
        }),
      );
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    return () => observer.disconnect();
    // (links change with the project)
  }, [info.data]); // eslint-disable-line react-hooks/exhaustive-deps
  const lit = new Set(hovered === null ? [] : paths.filter((path) => path.ends.includes(hovered)).flatMap((path) => path.ends));
  return (
    <Panel title="How the project fits together" note="models are fitted to data · hover a box to follow its links" className="home-map">
      <div className="pmap-scroll">
        <div className="pmap" ref={map}>
          <svg className="pmap-edges" width={size[0]} height={size[1]} aria-hidden="true">
            {paths.map((path) => (
              <path key={path.key} d={path.d} data-lit={(hovered !== null && path.ends.includes(hovered)) || undefined} />
            ))}
          </svg>
          {COLUMNS.map((column) => {
            const blocks = column.folders.flatMap((folder) => (order[folder] ?? []).map((name) => ({ folder, name })));
            const boxes = blocks.filter(({ folder, name }) => linked.has(id(folder, name)));
            return (
              <div key={column.title} className="pmap-column">
                <small>
                  {column.title} · {blocks.length}
                </small>
                {boxes.map(({ folder, name }) => {
                  const key = id(folder, name);
                  return (
                    <button
                      key={key}
                      type="button"
                      className="pmap-node"
                      data-node={key}
                      data-lit={hovered === key || undefined}
                      data-dim={(hovered !== null && !lit.has(key) && hovered !== key) || undefined}
                      onMouseEnter={() => setHovered(key)}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered(key)}
                      onBlur={() => setHovered(null)}
                      onClick={() => go({ kind: 'block', folder, name })}
                    >
                      <b>{name}</b>
                      <span>{folder === 'setups' && project !== null ? <FitterWord project={project} name={name} /> : describe(folder, name, info.data?.links ?? [])}</span>
                    </button>
                  );
                })}
                {column.folders.map((folder) => {
                  const loose = (order[folder] ?? []).filter((name) => !linked.has(id(folder, name)));
                  return (
                    loose.length > 0 && (
                      <div key={folder} className="pmap-loose">
                        <span>{LOOSE[folder]}</span>
                        <div className="pmap-chips">
                          {loose.map((name) => (
                            <button key={name} type="button" className="pmap-chip" onClick={() => go({ kind: 'block', folder, name })}>
                              {name}
                            </button>
                          ))}
                        </div>
                      </div>
                    )
                  );
                })}
                {column.folders.includes('observations') && unpaired.length > 0 && (
                  <div className="pmap-loose">
                    <span>datasets in no fit yet</span>
                    <div className="pmap-chips">
                      {unpaired.map((name) => (
                        <button key={name} type="button" className="pmap-chip" onClick={() => go({ kind: 'block', folder: 'datasets', name })}>
                          {name}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {blocks.length === 0 && <p className="pmap-none">None yet.</p>}
              </div>
            );
          })}
        </div>
      </div>
    </Panel>
  );
}

// What the blocks with no link of each column are
const LOOSE: Record<string, string> = {
  observations: 'in no fit yet',
  setups: 'of nothing yet',
  galaxies: 'in no fit yet',
  lenses: 'lenses in no fit yet',
};

// The order of the blocks of each column of the map, so that its links
// cross little: the fits by the place of their data, the galaxies and the
// lenses by that of their fits, and the data again by that of their fits
// (each by the
// mean place of what it links to; those that link to nothing last, in the
// order of their names)
function mapOrder(pieces: Record<string, string[]>, links: Link[]): Record<string, string[]> {
  const order: Record<string, string[]> = { observations: [...(pieces.observations ?? [])] };
  const place = (folder: string, name: string) => order[folder]?.indexOf(name) ?? -1;
  const neighbours = (folder: string, name: string, other: string) =>
    links.flatMap((link) =>
      link.source.folder === folder && link.source.name === name && link.target.folder === other
        ? [link.target.name]
        : link.target.folder === folder && link.target.name === name && link.source.folder === other
          ? [link.source.name]
          : [],
    );
  const by = (folder: string, other: string, names: string[]) => {
    const mean = (name: string) => {
      const places = neighbours(folder, name, other).map((each) => place(other, each)).filter((at) => at >= 0);
      return places.length ? places.reduce((a, b) => a + b, 0) / places.length : Infinity;
    };
    return [...names].sort((a, b) => mean(a) - mean(b));
  };
  order.setups = by('setups', 'observations', pieces.setups ?? []);
  order.galaxies = by('galaxies', 'setups', pieces.galaxies ?? []);
  order.lenses = by('lenses', 'setups', pieces.lenses ?? []);
  order.observations = by('observations', 'setups', order.observations);
  return order;
}

// The datasets no fit pairs with an observation (a comparison does not
// fit them)
function unpairedOf(pieces: Record<string, string[]>, links: Link[]): string[] {
  return (pieces.datasets ?? []).filter((name) => !links.some((link) => link.source.folder === 'setups' && link.target.folder === 'datasets' && link.target.name === name));
}

// A word on a galaxy, a lens or an observation of the map: how many fits
// it is in (not the comparisons of the Studio); a lens says it is one,
// beside the galaxies of its column
function describe(folder: string, name: string, links: Link[]): string {
  const fits = links.filter((link) => link.source.folder === 'setups' && link.target.folder === folder && link.target.name === name).length;
  return `${folder === 'lenses' ? 'lens · ' : ''}in ${fits} ${fits === 1 ? 'fit' : 'fits'}`;
}

// A word on a fit of the map: its fitter, a block of the project or its
// own (written in the fit, which no link says), else none yet
function FitterWord({ project, name }: { project: string; name: string }) {
  const piece = usePiece(useBlockPath(project, 'setups', name)).data;
  const defs = useSchema().data?.$defs as Defs | undefined;
  if (piece === undefined) return <>…</>;
  const fitter = isObject(piece) ? piece.fitter : undefined;
  if (typeof fitter === 'string') return <>with {fitter}</>;
  if (isObject(fitter) && typeof fitter.type === 'string') return <>with {titleOf(defs, 'fitter', fitter.type)}</>;
  return <>no fitter yet</>;
}

// What runs, in brief (the Activity drawer of the bar has it all)
function Now() {
  const renders = useRenders().data ?? [];
  const jobs = (useJobs().data ?? []).filter((job) => !job.preview && (job.state === 'running' || job.state === 'queued'));
  const items = [
    ...renders.map((render) => ({ key: render.id, title: 'Render', text: `${render.what} · ${render.stage} · ${Math.round(render.elapsed)} s` })),
    ...jobs.map((job) => ({ key: job.id, title: job.task === 'prep' ? 'Prepare' : job.task, text: `${job.state === 'queued' ? 'waiting' : 'running'}` })),
  ];
  return (
    <Panel title="Now" note="the Activity drawer, in brief">
      {items.length === 0 ? <p className="note">Nothing runs.</p> : items.slice(0, 4).map((item) => (
        <div key={item.key} className="home-line">
          <b>{item.title}</b>
          <span>{item.text}</span>
        </div>
      ))}
    </Panel>
  );
}

// The next steps, from the links of the project: what nothing uses yet,
// and what is named but missing
function NextSteps() {
  const { project, go } = useStudio();
  const info = useProject(project);
  const links = info.data?.links ?? [];
  const names = (folder: string) => info.data?.pieces[folder] ?? [];
  const used = (folder: string, name: string) => links.some((link) => link.target.folder === folder && link.target.name === name);
  const steps: { key: string; text: string; act: string; run: () => void; tone: 'err' | 'warn' | 'go' }[] = [
    ...links
      .filter((link) => link.missing)
      .map((link) => ({
        key: `missing/${link.source.folder}/${link.source.name}/${link.target.name}`,
        text: `The ${kindOf(link.source.folder).toLowerCase()} ${link.source.name} names the ${kindOf(link.target.folder).toLowerCase()} ${link.target.name}, which is missing.`,
        act: 'Open it',
        run: () => go({ kind: 'block', folder: link.source.folder, name: link.source.name }),
        tone: 'err' as const,
      })),
    ...unpairedOf(info.data?.pieces ?? {}, links).map((name) => ({
      key: `pair/${name}`,
      text: `The dataset ${name} is in no fit yet.`,
      act: 'Open it',
      run: () => go({ kind: 'block', folder: 'datasets', name }),
      tone: 'warn' as const,
    })),
    ...(['galaxies', 'lenses'] as const).flatMap((folder) =>
      names(folder)
        .filter((name) => !used(folder, name))
        .map((name) => ({
          key: `fit/${folder}/${name}`,
          text: `The ${kindOf(folder).toLowerCase()} ${name} is in no fit yet.`,
          act: 'Open it',
          run: () => go({ kind: 'block', folder, name }),
          tone: 'go' as const,
        })),
    ),
  ];
  return (
    <Panel title="Next steps" note="from the links of the project">
      {steps.length === 0 ? <p className="note">Everything is used, and nothing is missing.</p> : steps.slice(0, 6).map((step) => (
        <div key={step.key} className="home-next" data-tone={step.tone}>
          <span className="dot" />
          <span>{step.text}</span>
          <Button kind="small" onClick={step.run}>
            {step.act}
          </Button>
        </div>
      ))}
      {steps.length > 6 && <p className="note">and {steps.length - 6} more</p>}
    </Panel>
  );
}

function Runs() {
  const { project } = useStudio();
  const runs = [...(useProject(project).data?.runs ?? [])].reverse();
  return (
    <Panel title="Runs" note="of the fits of the project">
      {runs.length === 0 ? <p className="note">No run yet.</p> : runs.slice(0, 6).map((run) => (
        <div key={run.path} className="home-line">
          <b className="mono">{run.setup}/{run.number}</b>
        </div>
      ))}
    </Panel>
  );
}

function Recent() {
  const { visited, go } = useStudio();
  const blocks = visited.filter((screen) => screen.kind === 'block').slice(0, 6);
  return (
    <Panel title="Recent" note="opened last">
      {blocks.length === 0 ? <p className="note">Nothing opened yet.</p> : blocks.map((screen) => screen.kind === 'block' && (
        <button key={`${screen.folder}/${screen.name}`} type="button" className="home-recent" onClick={() => go(screen)}>
          <small>{kindOf(screen.folder)}</small>
          <b>{screen.name}</b>
        </button>
      ))}
    </Panel>
  );
}

// The notes of the project (its README.md): what it asks, and what next
function Notes() {
  const { project } = useStudio();
  // (asked for only of a project that has them)
  const notes = useNotes(useProject(project).data?.notes ? project : null);
  const save = useSaveNotes(project ?? '');
  const older = useOlder();
  // (the text as edited; null: as saved)
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? notes.data ?? '';
  const changed = text !== null && text !== (notes.data ?? '');
  useUnsaved(changed);
  // (as saved now, unless edited since)
  const saveText = () => save.mutate(shown, { onSuccess: () => setText((now) => (now === shown ? null : now)) });
  return (
    <Panel title="Notes" note="README.md of the project">
      <textarea
        className="home-notes"
        value={shown}
        placeholder="What the project asks, and what comes next."
        aria-label="The notes of the project"
        onChange={(event) => setText(event.target.value)}
      />
      {save.error && <p className="error">{save.error.message}</p>}
      {changed && (
        <div className="home-notes-actions">
          <Button onClick={() => setText(null)}>Revert</Button>
          <Button kind="primary" disabled={save.isPending || older} title={older ? UPDATE_FIRST : undefined} onClick={saveText}>
            Save the notes
          </Button>
        </div>
      )}
    </Panel>
  );
}
