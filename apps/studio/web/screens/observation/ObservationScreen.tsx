// The screen of an observation of the project: how an instrument sees the
// galaxies, on a sampling of its own (the data a fit pairs it with have
// theirs), or on that of those data, if it gives none: its picture is then
// on that of the first dataset a fit pairs it with. Its sheet sets it (see
// Sheet: its kind first, which decides the rest; its sampling; its
// instrument; its light and noise), and its picture shows a galaxy as it
// sees it beside the galaxy itself (see ObservationPicture). The
// problems the library finds in it, alone, and what it notes as it
// makes the picture are at their rows, and counted in the bar. Its
// options are edited as a whole, and saved or reverted (see useEditedPiece).
import { useMemo, useState } from 'react';
import {
  hasOption,
  memberOf,
  propertiesOf,
  resolveRef,
  titleOf,
  type Defs,
} from '@/entities/library/schema';
import { go, useProjectPath } from '@/entities/location/pageLocation';
import { instrumentParts } from '@/entities/observation/kinds';
import { otherKeys } from '@/entities/observation/sections';
import { useProject } from '@/entities/project/queries';
import { OptionsContext } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRow';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { objectAt, withKey, type Options } from '@/shared/lib/options';
import type { Problem } from '@/shared/lib/problems';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { ObservationPicture } from './picture/ObservationPicture';
import { useObservationPicture } from './picture/useObservationPicture';
import { InstrumentSections } from './sheet/InstrumentSections';
import { KindSection } from './sheet/KindSection';
import { LightSection } from './sheet/LightSection';
import { SamplingSections } from './sheet/SamplingSections';
import { useCopyFromDataset } from './useCopyFromDataset';
import { useObservationDraft } from './useObservationDraft';

export function ObservationScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const head = usePieceHead(project, 'observations', name);
  const info = useProject(project).data;
  const draft = useObservationDraft(project, name);
  const { edited, instrument, fromData, sampled, psf, lsf } = draft;
  const { options, set, defs, pieces } = edited;
  const copied = useCopyFromDataset(project, edited);

  // The parts of its instrument that are hidden in the picture, not saved
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const hide = (key: string) =>
    setHidden((now) =>
      now.has(key) ? new Set([...now].filter((k) => k !== key)) : new Set([...now, key]),
    );
  const pictured = useMemo(() => sampled && withoutParts(sampled, hidden), [sampled, hidden]);
  const drawn = useObservationPicture({
    project,
    options: pictured,
    canDraw: draft.canDraw,
    measured: draft.measured,
  });

  const problems: Problem[] = [
    ...draft.problems,
    ...(copied.problem ? [copied.problem] : []),
    ...drawn.notes.map(({ message }) => ({ severity: 'warning' as const, path: [], message })),
  ];
  const member = options ? memberOf(defs, 'observation', options.type) : undefined;
  const title = (family: string, type: unknown) =>
    type === undefined ? '—' : titleOf(defs, family, String(type));
  // A quantity of an observation with channels starts in their unit: e.g. the width of its
  // LSF in km/s
  const channelUnit = member && hasOption(member, 'spectral') ? unitOfChannels(defs) : null;
  const datasets = pieces.datasets ?? [];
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
                value={{ defs, pieces, fromData, units: channelUnit ? [channelUnit] : [] }}
              >
                <Sheet label="The observation">
                  <KindSection options={options} member={member} onChange={set} />
                  {member && (
                    <>
                      <SamplingSections
                        options={options}
                        member={member}
                        sampling={draft.measured.sampling}
                        onChange={set}
                        datasets={datasets.map((name) => ({
                          name,
                          kind: title('dataset', info?.pieceOf('datasets', name)?.type),
                        }))}
                        onCopy={copied.copyAll}
                      />
                      {hasOption(member, 'instrument') && (
                        <InstrumentSections
                          options={options}
                          takes={instrumentParts(member, defs)}
                          onChange={set}
                          shared={{ psf: draft.psfOptions, lsf: draft.lsfOptions }}
                          widths={draft.widths}
                          datasets={datasets}
                          onCopyBeam={copied.copyBeam}
                          hidden={hidden}
                          onHide={hide}
                        />
                      )}
                      <LightSection
                        options={options}
                        member={member}
                        noise={draft.noiseOptions}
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
                drawn={drawn}
                kindTitle={title('observation', options.type)}
                pair={draft.pair}
                unsampled={draft.unsampled}
                hasPsf={instrument.psf != null}
                psf={hidden.has('psf') ? null : psf}
                lsf={hidden.has('lsf') ? null : lsf}
                galaxies={pieces.galaxies ?? []}
                onOpenGalaxy={(name) => go({ kind: 'piece', folder: 'galaxies', name })}
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// An observation as its picture draws it: without the parts of its instrument that are
// hidden; without a PSF, without its unit too, of light per beam, which needs one
function withoutParts(options: Options, hidden: ReadonlySet<string>): Options {
  if (hidden.size === 0) return options;
  const kept = Object.entries(objectAt(options, 'instrument')).filter(([key]) => !hidden.has(key));
  const next = withKey(options, 'instrument', kept.length ? Object.fromEntries(kept) : undefined);
  return hidden.has('psf') ? withKey(next, 'unit', undefined) : next;
}

// The unit of the channels of an observation, as its schema gives it
// (that of the width of the channels of a spectral axis), if any
function unitOfChannels(defs: Defs | undefined): string | null {
  const step = defs
    ? propertiesOf(resolveRef({ $ref: '#/$defs/SpectralAxis' }, defs)).step
    : undefined;
  return typeof step?.unit === 'string' ? step.unit : null;
}
