// The next run of a fit, before it runs: what it fits (see SetupMap),
// the checks of its recipe (its problems as the library finds them, and
// what to know: its parameters, those free without a range, an
// observation without data, no fitter), and the board at its starts (see
// Board): the model at the starts of its parameters against the data,
// through each of its observations, as a fit evaluates it, with the
// reduced χ² there beside that of its last run, so that a mistake costs
// seconds, not a run.
import { significant } from '../../components/format';
import { useMemo } from 'react';
import { useFileText, useRuns, useSchema } from '../../api/queries';
import type { Defs } from '../../components/SchemaForm';
import { isObject } from '../galaxy/options';
import { FitBoard, typeOf } from './Board';
import { useItemOptions, type SetupParam } from './Recipe';
import { itemsOf, type Options } from './recipe';
import { useFitRuns } from './Runs';
import { SetupMap } from './SetupMap';

interface Problem {
  severity: string;
  path: (string | number)[];
  message: string;
}

export function StartView({ path, setup, params, problems, pending, failed }: { path: string; setup: Options | undefined; params: SetupParam[]; problems: Problem[]; pending: boolean; failed: string | null }) {
  const errors = problems.filter((p) => p.severity === 'error');
  const ready = setup !== undefined && !pending && failed === null && errors.length === 0 && params.length > 0;
  // (the project of the setup, and its name: setups/<name>.yaml or .json)
  const [project, file] = path.split('/setups/');
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const last = useLastResult(project, file?.replace(/\.(yaml|json)$/, '') ?? '', path);
  const seen = useItemOptions(project, setup ?? {}, 'observations');
  return (
    <div className="fx-scroll">
      <div className="fx-view-grid">
        {setup && <SetupMap project={project} setup={setup} defs={defs} />}
        <Checks setup={setup} params={params} problems={problems} pending={pending} failed={failed} />
        {ready ? (
          <FitBoard
            title="At the starts"
            name={file?.replace(/\.(yaml|json)$/, '') ?? 'fit'}
            path={path}
            setup={setup}
            observations={itemsOf(setup, 'observations').map((item, i) => ({ name: item.piece ?? item.name, type: typeOf(seen[i]) }))}
            model="Model"
            head={last && <span className="fx-faint fx-small">· run {last.title} ended at {significant(last.chi2, 4)}</span>}
          />
        ) : (
          <div className="fx-card fx-wait-card">The board shows the model at its starts once the recipe has no error.</div>
        )}
      </div>
    </div>
  );
}

// The last run of a fit that has a result, and the reduced χ² of its best
// fit (none if no run has one)
function useLastResult(project: string, name: string, path: string): { title: string; chi2: number } | null {
  const entries = useFitRuns(project, name, path).filter((entry) => entry.run !== null);
  const manifests = useRuns(entries.map((entry) => entry.run!));
  const found = entries
    .map((entry, i) => ({ entry, product: manifests[i]?.products.find((p) => p.kind === 'fit_result') }))
    .filter(({ product }) => product !== undefined)
    .at(-1);
  const title = found?.entry.title ?? null;
  const text = useFileText(found ? `${found.entry.run}/${String(found.product!.path)}` : null);
  return useMemo(() => {
    if (title === null || !text.data) return null;
    const chi2 = (JSON.parse(text.data) as { solutions?: { reduced_chi2?: number | null }[] }).solutions?.[0]?.reduced_chi2;
    return typeof chi2 === 'number' && Number.isFinite(chi2) ? { title, chi2 } : null;
  }, [title, text.data]);
}

function Checks({ setup, params, problems, pending, failed }: { setup: Options | undefined; params: SetupParam[]; problems: Problem[]; pending: boolean; failed: string | null }) {
  const lines: { sign: 'ok' | 'warn' | 'error' | 'info'; text: string }[] = [];
  if (failed) lines.push({ sign: 'error', text: failed });
  for (const p of problems) lines.push({ sign: p.severity === 'error' ? 'error' : 'warn', text: `${plain(p.message)}${p.path.length ? ` (${p.path.join(' › ')})` : ''}` });
  if (setup && !pending && !failed && !problems.some((p) => p.severity === 'error') && params.length > 0) {
    const free = params.filter((p) => isObject(p.properties[p.name]));
    const tied = params.filter((p) => typeof p.properties[p.name] === 'string').length;
    lines.unshift({ sign: 'ok', text: `The library sets the fit up: ${free.length} free parameters, ${params.length - free.length - tied} fixed${tied ? `, ${tied} tied` : ''}.` });
    const loose = free.filter((p) => {
      const property = p.properties[p.name] as Options;
      return typeof property.min !== 'number' || typeof property.max !== 'number';
    });
    if (loose.length) lines.push({ sign: 'info', text: `Free without a range: ${loose.map((p) => p.name).join(', ')}. Samplers need one (least squares does not).` });
  }
  if (setup && setup.fitter === undefined) lines.push({ sign: 'warn', text: 'No fitter yet: choose one to run the fit.' });
  if (setup && itemsOf(setup, 'galaxies').length === 0) lines.push({ sign: 'warn', text: 'No galaxy yet: add one in the recipe.' });
  if (setup && itemsOf(setup, 'observations').length === 0) lines.push({ sign: 'warn', text: 'No observation yet: add one in the recipe.' });
  const signs = { ok: '✓', warn: '!', error: '✕', info: '·' };
  return (
    <div className="fx-card fx-checks">
      <div className="fx-card-head">
        <h2>Before it runs</h2>
        <span className="fx-faint fx-small">{pending ? 'checking…' : 'checked as the recipe changes'}</span>
      </div>
      <ul>
        {lines.map((line, i) => (
          <li key={i} data-sign={line.sign}>
            <span className="fx-sign">{signs[line.sign]}</span>
            <span>{line.text}</span>
          </li>
        ))}
        {lines.length === 0 && <li data-sign="info">{pending ? 'Checking the recipe…' : 'Nothing to check yet.'}</li>}
      </ul>
    </div>
  );
}

// (a message of the library without the class of its error)
export function plain(message: string): string {
  return message.replace(/^[A-Za-z]+Error: /, '');
}
