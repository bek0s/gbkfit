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
import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useState } from 'react';
import { datasetSamplingQuery, useDatasetSampling } from '@/entities/dataset/queries';
import {
  hasOption,
  memberOf,
  propertiesOf,
  resolve,
  titleOf,
  type Defs,
} from '@/entities/library/schema';
import { go, useProjectPath } from '@/entities/location/place';
import { instrumentParts } from '@/entities/observation/kinds';
import { likeDataset, withSampling } from '@/entities/observation/otherKind';
import { useObservationDescription } from '@/entities/observation/queries';
import { otherKeys } from '@/entities/observation/sections';
import { usePiece } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { useLsfDrawing } from '@/entities/response/queries';
import { ellipseOf } from '@/entities/response/widths';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import { OptionsContext } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRow';
import type { Piece } from '@/shared/api/contract';
import { isObject, objectAt, textAt, withKey, type Options } from '@/shared/lib/options';
import { hasError, type Problem } from '@/shared/lib/problems';
import { KMS } from '@/shared/lib/units';
import { Section } from '@/shared/ui/sheet/Section';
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
  const lsfOptions = isObject(instrument.lsf) ? instrument.lsf : lsfQuery.data?.content;
  // (its problems as the library finds them, alone)
  const alone = options ? { project, content: options } : null;
  const described = useObservationDescription(alone);
  // (of one that takes its sampling from the data of a fit: the first
  // dataset it is paired with, and the observation on the sampling of it)
  const fromData = described.data?.from_data ?? [];
  const pair = fromData.length > 0 ? info?.pairs.find((p) => p.observation === name) : undefined;
  const givenByData = useDatasetSampling(
    pair ? { project, dataset: pair.dataset, type: String(options?.type ?? '') } : null,
  );
  const onData = pair ? givenByData.data?.sampling : undefined;
  const sampled = useMemo(
    () => (options && onData ? withSampling(options, onData) : options),
    [options, onData],
  );
  const paired = alone && pair ? { ...alone, dataset: pair.dataset } : null;
  const ofPair = useObservationDescription(paired);
  const { data: { sampling } = {}, isPlaceholderData: isOld } = pair ? ofPair : described;
  // (its LSF drawn on its channels, which widths in channels and Hanning
  // smoothing are of)
  const channel = sampling?.channels ? Math.abs(sampling.channels.width) : null;
  const lsfDrawing = useLsfDrawing(
    lsfOptions
      ? {
          project,
          content: lsfOptions,
          rest: textAt(objectAt(options ?? {}, 'spectral'), 'rest'),
          unit: KMS,
          data_channel_width: channel,
        }
      : null,
  );

  // (a dataset copied: all that it gives, or the beam of its data as the
  // PSF, into the options as they are once it is read; what went wrong, at
  // the row of what was copied, until the next edit)
  const client = useQueryClient();
  const givenBy = (dataset: string, type?: string) =>
    client.fetchQuery(datasetSamplingQuery({ project, dataset, type }));
  const [copyProblem, setCopyProblem] = useState<Problem | null>(null);
  // (what the library notes as it makes the picture, warnings)
  const [notes, setNotes] = useState<string[]>([]);
  // (the parts of its instrument hidden in the picture, not saved)
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  useEffect(() => setCopyProblem(null), [options]);
  const set = edited.set;
  const copyDataset = async (dataset: string) => {
    try {
      const given = await givenBy(dataset);
      edited.edit((now) => likeDataset(now, given, defs));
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
      const given = await givenBy(dataset, String(options.type));
      if (!given.psf) throw new Error(given.psf_problem ?? 'the data have no beam');
      edited.edit((now) =>
        withKey(now, 'instrument', { ...objectAt(now, 'instrument'), psf: given.psf }),
      );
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
    ...described.problems,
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
    !described.isCurrent || (pair && givenByData.isPending)
      ? null
      : !hasError(described.problems) && (fromData.length === 0 || onData !== undefined);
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
  const psfWidth = described.data?.psf?.width;
  const psf = instrument.psf != null && psfWidth ? ellipseOf(psfWidth) : null;
  const widths = {
    psf: psfText(psf, sampling?.field?.pixel_scale[0] ?? null),
    lsf: instrument.lsf != null && lsfDrawing.data ? lsfText(lsfDrawing.data.fwhm, channel) : null,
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
                        sampling={sampling}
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
                      {otherKeys(member).length > 0 && (
                        <Section id="ob-others" title="Other options">
                          <OptionRows
                            node={member}
                            keys={otherKeys(member)}
                            value={options}
                            path={[]}
                            onChange={set}
                          />
                        </Section>
                      )}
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
                observation={{ asked: paired ?? { project, content: options }, sampling, isOld }}
                hasPsf={instrument.psf != null}
                psf={hidden.has('psf') ? null : psf}
                lsf={
                  instrument.lsf != null && !hidden.has('lsf') && lsfDrawing.data
                    ? { values: lsfDrawing.data.values, step: lsfDrawing.data.channel_width }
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
