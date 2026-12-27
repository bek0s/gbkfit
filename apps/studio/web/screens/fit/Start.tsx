// The next run of a fit, before it runs: what it fits (see SetupMap),
// the checks of its recipe (its problems as the library finds them, and
// what to know: its parameters, those free without a range, an
// observation without data, no fitter; how long it takes), and the board at its starts (see
// Board): the model at the starts of its parameters against the data,
// through each of its observations, as a fit evaluates it, with the
// reduced χ² there beside that of its last run, so that a mistake costs
// seconds, not a run.
import { significant } from '../../components/format';
import { upperFirst } from '@mantine/hooks';
import { useMemo } from 'react';
import { useFileText, useRuns, useSchema, useSetupCost, useSetupStartChi2 } from '../../api/queries';
import type { Defs } from '../../components/schema';
import { FitBoard, observationType } from './Board';
import { countsText } from './FitParams';
import { useItemOptions, type SetupParam } from './Recipe';
import { itemsOf, type Options } from './recipe';
import { useFitRuns } from './Runs';
import { SetupMap } from './SetupMap';
import { costText } from './time';
import { hasError, useProblemList, type Problem } from '../../components/Problems';

export function StartView({ path, setup, params, problems, refusal, pending, failed }: { path: string; setup: Options | undefined; params: SetupParam[]; problems: Problem[]; refusal: string | null; pending: boolean; failed: string | null }) {
  // (also of a recipe with an error: the model may not need what is wrong,
  // e.g. a limit for the fitter; else the board keeps its last picture)
  const isDrawn = setup !== undefined && params.length > 0;
  // (the project of the setup, and its name: setups/<name>.yaml or .json)
  const [project, file] = path.split('/setups/');
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const last = useLastResult(project, file?.replace(/\.(yaml|json)$/, '') ?? '', path);
  const seen = useItemOptions(project, setup ?? {}, 'observations');
  return (
    <div className="fx-scroll">
      <div className="fx-view-grid">
        {setup && <SetupMap project={project} setup={setup} defs={defs} />}
        <Checks path={path} setup={setup} params={params} problems={problems} refusal={refusal} pending={pending} failed={failed} />
        {isDrawn ? (
          <FitBoard
            title="At the starts"
            name={file?.replace(/\.(yaml|json)$/, '') ?? 'fit'}
            path={path}
            setup={setup}
            observations={itemsOf(setup, 'observations').map((item, i) => ({ name: item.piece ?? item.name, type: observationType(seen[i]) }))}
            model="Model"
            head={last && <span className="fx-faint fx-small">· run {last.title} ended at {significant(last.chi2, 4)}</span>}
          />
        ) : (
          <div className="fx-card fx-wait-card">The board shows the model at its starts once the recipe has a galaxy and an observation.</div>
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

function Checks({ path, setup, params, problems, refusal, pending, failed }: { path: string; setup: Options | undefined; params: SetupParam[]; problems: Problem[]; refusal: string | null; pending: boolean; failed: string | null }) {
  // (a model is timed once the board has its first one, which comes first)
  const evaluated = useSetupStartChi2(path, setup) !== null;
  const cost = useSetupCost(path, setup, countsText(params), evaluated && refusal === null && !hasError(problems));
  const lines: { sign: 'ok' | 'warn' | 'error' | 'info'; text: string; place?: string; lead?: () => void }[] = [];
  if (failed) lines.push({ sign: 'error', text: failed });
  // (each with its field, which a click shows)
  for (const { problem, place, lead } of useProblemList()) lines.push({ sign: problem.severity === 'error' ? 'error' : 'warn', text: problem.message, place, lead });
  if (setup && !pending && !failed && !hasError(problems) && params.length > 0) {
    lines.unshift({ sign: 'ok', text: `The library sets the fit up. Parameters: ${countsText(params)}.` });
    if (cost.data) lines.push({ sign: 'info', text: costText(cost.data, typeof setup.workers === 'number' ? setup.workers : 1) });
    else if (cost.error) lines.push({ sign: 'warn', text: `Its time is not known: ${cost.error.message}` });
    else if (refusal === null) lines.push({ sign: 'info', text: 'Timing a model…' });
  }
  if (setup && setup.fitter == null) lines.push({ sign: 'warn', text: 'No fitter yet: choose one to run the fit.' });
  // (why it cannot be fitted, if no problem says it, as that of no data does)
  else if (refusal !== null && !problems.some((p) => p.message.includes(refusal))) lines.push({ sign: 'warn', text: `${upperFirst(refusal)}.` });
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
            {line.place ? (
              <button type="button" title="Show it" onClick={line.lead}>
                <span className="fx-place">{line.place}</span>: {line.text}
              </button>
            ) : (
              <span>{line.text}</span>
            )}
          </li>
        ))}
        {lines.length === 0 && <li data-sign="info">{pending ? 'Checking the recipe…' : 'Nothing to check yet.'}</li>}
      </ul>
    </div>
  );
}
