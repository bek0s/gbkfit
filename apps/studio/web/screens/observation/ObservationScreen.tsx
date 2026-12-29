// The screen of an observation of the project: how an instrument sees the
// galaxies, on a sampling of its own (the data a fit pairs it with have
// theirs), or on that of those data, if it gives none: its picture is then
// on that of the first dataset a fit pairs it with. Its sheet sets it (see
// Sheet: its kind first, which decides the rest; its sampling; its
// instrument; its light and noise), and its picture shows a galaxy as it
// sees it beside the galaxy itself (see ObservationPicture). The
// problems the library finds in it, alone, and what it notes as it
// makes the picture are at their rows, and counted in the bar. Its
// options are edited as a whole, and saved or reverted (see useEditedBlock).
import { useEffect, useMemo, useState } from 'react';
import { useDatasetGives, useGivenByDataset } from '@/entities/dataset/queries';
import {
  isObject,
  memberOf,
  propertiesOf,
  resolve,
  titleOf,
  withKey,
  type Defs,
  type Options,
} from '@/entities/library/schema';
import {
  hasOption,
  instrumentParts,
  likeDataset,
  objectAt,
  psfEllipse,
  textAt,
  withSampling,
} from '@/entities/observation/observationOptions';
import { usePiece } from '@/entities/piece/queries';
import { go, useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import { OptionsContext } from '@/features/options/context';
import type { Piece } from '@/shared/api/contract';
import {
  useLsfView,
  useObservationDescription,
  useObservationSampling,
  usePsfView,
} from '@/shared/api/queries';
import { hasError, type Problem } from '@/shared/lib/problems';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { ObservationPicture } from './picture/ObservationPicture';
import { InstrumentSections } from './sheet/InstrumentSections';
import { KindBlock } from './sheet/KindBlock';
import { LightSection } from './sheet/LightSection';
import { SamplingSections } from './sheet/SamplingSections';
import { lsfText, psfText } from './sheet/widthText';

// A piece of the project that an observation names, as read: its options;
// undefined while it is read, null if it cannot be (not in the project,
// or unreadable: its problems say why)
function readOf(query: { data?: Piece; isLoading: boolean }): Options | null | undefined {
  return query.isLoading ? undefined : (query.data?.content ?? null);
}

export function ObservationScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedBlock(project, 'observations', name);
  const head = useBlockHead(project, 'observations', name);
  const options = edited.options;
  const defs = edited.defs;
  const blocks = edited.blocks;
  const info = useProject(project).data;
  const named = (folder: string, value: unknown) =>
    typeof value === 'string' && (blocks[folder] ?? []).includes(value) ? value : null;

  // (its PSF, LSF and noise, of the project or given in place)
  const instrument = options ? objectAt(options, 'instrument') : {};
  const psfQuery = usePiece(project, 'psfs', named('psfs', instrument.psf));
  const lsfQuery = usePiece(project, 'lsfs', named('lsfs', instrument.lsf));
  const noiseQuery = usePiece(project, 'noise', named('noise', options?.noise));
  const psfPiece = psfQuery.data?.content;
  const lsfPiece = lsfQuery.data?.content;
  const noisePiece = noiseQuery.data?.content;
  const psfOptions = isObject(instrument.psf) ? instrument.psf : psfPiece;
  const lsfOptions = isObject(instrument.lsf) ? instrument.lsf : lsfPiece;
  // (its problems as the library finds them, alone; asked again as the
  // pieces it names change)
  const pieces = [psfPiece, lsfPiece, noisePiece];
  const described = useObservationDescription(project, options, pieces);
  // (of one that takes its sampling from the data of a fit: the first
  // dataset it is paired with, and the observation on the sampling of it)
  const fromData = described.data?.from_data ?? [];
  const pair = fromData.length > 0 ? info?.pairs.find((p) => p.observation === name) : undefined;
  const givenByData = useGivenByDataset(
    project,
    pair?.dataset ?? null,
    String(options?.type ?? ''),
  );
  const onData = pair ? givenByData.data?.sampling : undefined;
  const sampled = useMemo(
    () => (options && onData ? withSampling(options, onData) : options),
    [options, onData],
  );
  const sampling = useObservationSampling(project, sampled, pieces);
  // (the widths of its PSF and LSF as the server draws them: the LSF of
  // its channels, which widths in channels and Hanning smoothing are of)
  const psfView = usePsfView(
    project,
    psfOptions ?? {},
    null,
    psfOptions !== undefined && typeof psfOptions.type === 'string',
  );
  const spectral = options ? objectAt(options, 'spectral') : {};
  const channel = sampling.data?.channels?.step ?? null;
  const lsfAt = {
    step: null,
    rest: textAt(spectral, 'rest'),
    unit: null,
    channel: channel === null ? null : Math.abs(channel),
  };
  const lsfView = useLsfView(
    project,
    lsfOptions ?? {},
    lsfAt,
    lsfOptions !== undefined && typeof lsfOptions.type === 'string',
  );

  // (a dataset copied: all that it gives, or the beam of its data as the
  // PSF; what went wrong, at the row of what was copied, until the next
  // edit)
  const gives = useDatasetGives();
  const [copyProblem, setCopyProblem] = useState<Problem | null>(null);
  // (what the library notes as it makes the picture, warnings)
  const [notes, setNotes] = useState<string[]>([]);
  // (the parts of its instrument hidden in the picture, not saved)
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  useEffect(() => setCopyProblem(null), [options]);
  const set = edited.set;
  const copyDataset = async (dataset: string) => {
    if (!options) return;
    try {
      set(likeDataset(options, await gives.mutateAsync({ project, dataset }), defs));
    } catch (e) {
      setCopyProblem({
        severity: 'error',
        path: ['sampling'],
        message: `${dataset}: ${(e as Error).message}`,
      });
    }
  };
  const copyBeam = async (dataset: string) => {
    if (!options) return;
    try {
      const given = await gives.mutateAsync({ project, type: String(options.type), dataset });
      if (!given.psf) throw new Error(given.psf_note ?? 'the data have no beam');
      set(withKey(options, 'instrument', { ...instrument, psf: given.psf }));
    } catch (e) {
      setCopyProblem({
        severity: 'error',
        path: ['instrument', 'psf'],
        message: `${dataset}: ${(e as Error).message}`,
      });
    }
  };

  const title = (family: string, type: unknown) =>
    type === undefined ? '—' : titleOf(defs, family, String(type));
  const member = options ? memberOf(defs, 'observation', options.type) : undefined;
  const problems: Problem[] = [
    ...(described.data?.problems ?? []),
    ...(copyProblem ? [copyProblem] : []),
    ...notes.map((note) => ({
      severity: 'warning' as const,
      path: [],
      message: note,
    })),
  ];
  // (whether it can be drawn: none of its problems is an error, and it has
  // a sampling; null while the problems of the options as they are come,
  // or the sampling of its data)
  const canDraw =
    !described.data || described.isPlaceholderData || (pair && givenByData.isPending)
      ? null
      : !hasError(described.data.problems) && (fromData.length === 0 || onData !== undefined);
  // (why one that takes its sampling from the data has none to be drawn on)
  const unsampled =
    fromData.length === 0 || onData || (pair && givenByData.isPending)
      ? null
      : givenByData.error
        ? `${pair?.dataset}: ${givenByData.error.message}`
        : 'No pixels of its own, and no fit with a dataset';
  // (a quantity of an observation with channels starts in their unit:
  // e.g. the width of its LSF in km/s)
  const channelUnit = member && hasOption(member, 'spectral') ? unitOfChannels(defs) : null;
  const datasets = blocks.datasets ?? [];
  const psf = instrument.psf == null ? null : psfEllipse(psfView.data?.axes);
  const widths = {
    psf: psfText(psf, sampling.data?.field?.step[0] ?? null),
    lsf:
      instrument.lsf == null
        ? null
        : lsfView.data
          ? lsfText(lsfView.data.fwhm, channel === null ? null : Math.abs(channel))
          : null,
  };
  // (the observation in the picture: without the parts hidden; without a
  // PSF, without its unit too, of light per beam, which needs one)
  const shown = sampled && hidden.size ? pictured(sampled, instrument, hidden) : sampled;
  const hide = (key: string) =>
    setHidden((now) =>
      now.has(key) ? new Set([...now].filter((k) => k !== key)) : new Set([...now, key]),
    );

  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        <ScreenState
          error={edited.error?.message}
          reading={!(options && defs) && 'the observation'}
        />
        {options && defs && (
          <SheetLayout
            sheet={
              <OptionsContext
                value={{ defs, blocks, fromData, units: channelUnit ? [channelUnit] : [] }}
              >
                <Sheet label="The observation">
                  <KindBlock options={options} member={member} onChange={set} />
                  {member && (
                    <>
                      <SamplingSections
                        options={options}
                        member={member}
                        sampling={sampling.data}
                        onChange={set}
                        datasets={datasets.map((name) => ({
                          name,
                          kind: title('dataset', info?.pieceOf('datasets', name)?.type),
                        }))}
                        onCopy={copyDataset}
                      />
                      {hasOption(member, 'instrument') && (
                        <InstrumentSections
                          options={options}
                          takes={instrumentParts(member, defs)}
                          onChange={set}
                          shared={{ psf: readOf(psfQuery), lsf: readOf(lsfQuery) }}
                          widths={widths}
                          datasets={datasets}
                          onCopyBeam={copyBeam}
                          hidden={hidden}
                          onHide={hide}
                        />
                      )}
                      <LightSection
                        options={options}
                        member={member}
                        noise={readOf(noiseQuery)}
                        onChange={set}
                      />
                    </>
                  )}
                </Sheet>
              </OptionsContext>
            }
            picture={
              <ObservationPicture
                project={project}
                options={shown ?? options}
                canDraw={canDraw}
                pair={pair ?? null}
                unsampled={unsampled}
                kindTitle={title('observation', options.type)}
                sampling={sampling.data}
                hasPsf={instrument.psf != null}
                psf={hidden.has('psf') ? null : psf}
                lsf={
                  instrument.lsf != null && !hidden.has('lsf') && lsfView.data
                    ? { values: lsfView.data.values, step: lsfView.data.step }
                    : null
                }
                hasNoise={options.noise != null}
                galaxies={blocks.galaxies ?? []}
                onNotes={setNotes}
                onOpenGalaxy={(name) => go({ kind: 'block', folder: 'galaxies', name })}
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// An observation as its picture draws it: without the parts of its
// instrument that are hidden; without a PSF, without its unit too (light
// per beam needs a beam; the picture then shows its model in its own
// unit)
function pictured(options: Options, instrument: Options, hidden: ReadonlySet<string>): Options {
  const kept = Object.fromEntries(Object.entries(instrument).filter(([key]) => !hidden.has(key)));
  const next = withKey(options, 'instrument', Object.keys(kept).length ? kept : undefined);
  return hidden.has('psf') ? withKey(next, 'unit', undefined) : next;
}

// The unit of the channels of an observation, as its schema gives it
// (that of the width of the channels of a spectral axis), if any
function unitOfChannels(defs: Defs | undefined): string | null {
  const step = defs
    ? propertiesOf(resolve({ $ref: '#/$defs/SpectralAxis' }, defs)).step
    : undefined;
  return typeof step?.unit === 'string' ? step.unit : null;
}
