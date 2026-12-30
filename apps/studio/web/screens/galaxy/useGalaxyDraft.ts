// The draft of a galaxy (see entities/galaxy/edited.ts): its options and the properties of its
// parameters. The library describes the draft while it changes, which gives its parameters and its
// problems.
import { useEffect, useMemo } from 'react';
import {
  isInStep,
  withChange,
  withDescription,
  type EditedGalaxy,
  type GalaxyChange,
  type GalaxyDescription,
} from '@/entities/galaxy/edited';
import { inTurn } from '@/entities/galaxy/moves';
import { useGalaxyDescription } from '@/entities/galaxy/queries';
import { useDefs, useLibrary } from '@/entities/library/queries';
import type { Properties } from '@/entities/parameter/param';
import { withPartsBefore } from '@/entities/parameter/transition';
import { useDraft, type DraftForm } from '@/features/drafts/useDraft';
import { useSaving } from '@/features/drafts/useSaving';
import { VALUED, withDefaultsOf } from '@/features/drafts/valued';
import { hasError, type Problem } from '@/shared/lib/problems';
import { useLast } from '@/shared/lib/useLast';
import { useSettled } from '@/shared/ui/hooks/useSettled';

const GALAXY: DraftForm<EditedGalaxy> = {
  ...VALUED,
  read: (piece) => ({ ...VALUED.read(piece), described: null, moves: [] }),
};

// A galaxy that the library has described, with the properties that belong to this description
export interface DescribedGalaxy extends GalaxyDescription {
  properties: Properties;
}

const NO_PROBLEMS: Problem[] = [];
const NO_RADII: (number[] | null)[] = [];

const describedOf = (galaxy: EditedGalaxy | undefined): DescribedGalaxy | undefined =>
  galaxy?.described && isInStep(galaxy)
    ? { ...galaxy.described, properties: galaxy.properties }
    : undefined;

export function useGalaxyDraft(project: string, name: string) {
  const draft = useDraft(project, { folder: 'galaxies', name }, GALAXY);
  const { value, edit, fill } = draft;
  const options = value?.options;
  const library = useLibrary();
  const defs = useDefs();

  // The library describes the options once they have settled. Until a new description comes, the
  // last one stays.
  const settled = useSettled(options, 200);
  const description = useGalaxyDescription(settled ? { project, content: settled } : null);
  const { isCurrent, problems } = description;
  const params = useMemo(() => description.data?.parameters ?? [], [description.data]);
  // Whether the library could make the galaxy. A galaxy without components has no parameters, so it
  // counts as made if there is no error.
  const isWhole = description.data?.is_whole ?? true;
  const isMade = isWhole && (params.length > 0 || !hasError(problems));
  const isValid = isCurrent && isMade;
  useEffect(() => {
    if (isValid && settled !== undefined && settled === options)
      fill((galaxy) => withDescription(galaxy, { options: settled, params }));
  }, [isValid, settled, options, params, fill]);

  // The galaxy to draw is the last one with a description. It is older than the draft just after an
  // edit of the options, and as long as the library cannot make the galaxy.
  const current = useMemo(() => describedOf(value), [value]);
  const drawn = useLast(current);
  const described = useLast(value?.described ?? undefined);
  // If the library can make only some parts of the galaxy, these have their new parameters, and the
  // other parts keep those of the last whole description. The properties do not change in this
  // case, so a part has its values again once its problem is solved.
  const partial = useMemo(
    () =>
      isCurrent && !isWhole && value !== undefined && settled === value.options
        ? withPartsBefore(value.described?.params ?? [], params, inTurn(value.moves), settled)
        : null,
    [isCurrent, isWhole, settled, params, value],
  );

  return {
    ...useSaving(draft, current ? withDefaultsOf(current.params) : null),
    value,
    // The galaxy as saved, which the filter "Changed" compares the properties with
    saved: draft.saved,
    isRead: value !== undefined,
    error: draft.error ?? library.error,
    edit: (change: (galaxy: EditedGalaxy) => GalaxyChange) =>
      edit((galaxy) => withChange(galaxy, change(galaxy))),
    defs,
    drawn,
    // Whether the library cannot make the galaxy. While a description is on its way, this is the
    // answer of the last one.
    failing: current === undefined && !isMade,
    // The parameters of the last description of the whole galaxy, or, if only some parts could be
    // made, the mix described above. `problems` are those of the current options.
    params: partial ?? described?.params ?? [],
    // Whether the first description of the galaxy is still to come
    isReading: description.isPending,
    problems: isCurrent ? problems : NO_PROBLEMS,
    // Whether the description below is that of the current options, and not of earlier ones
    isDescribed: isCurrent && settled === options,
    // The length of an arcsec at the galaxy, in kpc. Null if the galaxy has no distance, or if its
    // distance has a parameter.
    kpcPerArcsec: description.data?.kpc_per_arcsec ?? null,
    // The radii of the nodes of each component, e.g. of the rings of a disk. Null for a component
    // without nodes.
    nodeRadii: description.data?.node_radii ?? NO_RADII,
    // The components that the mass moves, by index. Null if this is not known: the galaxy could not
    // be made as a whole, or its description is still to come.
    movedByMass: isValid ? (description.data?.moved_by_mass ?? null) : null,
  };
}

export type GalaxyDraft = ReturnType<typeof useGalaxyDraft>;
