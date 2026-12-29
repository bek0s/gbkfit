// A galaxy being edited (see galaxy/edited.ts): its options and the
// properties of its parameters as one draft, described by the library as
// they change (its parameters and its problems).
import { useDebouncedValue } from '@mantine/hooks';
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
import { hasError } from '@/shared/lib/problems';
import { useLast } from '@/shared/lib/useLast';

const GALAXY: DraftForm<EditedGalaxy> = {
  ...VALUED,
  read: (piece) => ({ ...VALUED.read(piece), described: null, moves: [] }),
};

// A galaxy that the library has described, and its properties with it
export interface DescribedGalaxy extends GalaxyDescription {
  properties: Properties;
}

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

  // The description of the options, as they settle (the last stays while the
  // next comes)
  const [settled] = useDebouncedValue(options, 200);
  const description = useGalaxyDescription(settled ? { project, content: settled } : null);
  const isFresh = description.isSuccess && !description.isPlaceholderData;
  const params = useMemo(() => description.data?.parameters ?? [], [description.data]);
  const problems = description.data?.problems ?? [];
  const kpcPerArcsec = description.data?.kpc_per_arcsec ?? null;
  // (whether the library made the galaxy: as a whole, and with parameters,
  // or no components to have them)
  const isWhole = description.data?.is_whole ?? true;
  const isMade = isWhole && (params.length > 0 || !hasError(problems));
  const isValid = isFresh && isMade;
  useEffect(() => {
    if (isValid && settled !== undefined && settled === options)
      fill((galaxy) => withDescription(galaxy, { options: settled, params, kpcPerArcsec }));
  }, [isValid, settled, options, params, kpcPerArcsec, fill]);

  // The galaxy to draw: as it is once it is described, else as it last was
  // (just after an edit of its options, or if the library cannot make it)
  const current = useMemo(() => describedOf(value), [value]);
  const drawn = useLast(current);
  const described = useLast(value?.described ?? undefined);
  // (of a galaxy not made as a whole, shown while it is as it is: the
  // parameters of its parts made on their own, and of the others as they
  // were; the properties are not carried over to them, so that those of a
  // part with a problem stay as they are, for when it has none)
  const partial = useMemo(
    () =>
      isFresh && !isWhole && value !== undefined && settled === value.options
        ? withPartsBefore(value.described?.params ?? [], params, inTurn(value.moves), settled)
        : null,
    [isFresh, isWhole, settled, params, value],
  );

  return {
    ...useSaving(draft, current ? withDefaultsOf(current.params) : null),
    value,
    // As saved (what Changed compares its properties with)
    saved: draft.saved,
    isRead: value !== undefined,
    error: draft.error ?? library.error,
    edit: (change: (galaxy: EditedGalaxy) => GalaxyChange) =>
      edit((galaxy) => withChange(galaxy, change(galaxy))),
    defs,
    drawn,
    // Whether the library cannot make the galaxy as it is (and as it was
    // until now, while its description comes)
    failing: current === undefined && (!isMade || description.isError),
    // The parameters (of the last description of the whole, or those of the
    // parts made of the options shown), and the problems of these
    params: partial ?? described?.params ?? [],
    // Whether the library has not described the galaxy yet at all
    isReading: description.isPending,
    problems: isFresh ? problems : [],
    // The length (kpc) of an arcsec at the galaxy, if its distance has no
    // parameters (e.g. from its redshift), as the library gives it
    kpcPerArcsec,
    // The indices of its components that its mass moves (null: not known, of
    // a galaxy not made as a whole, or not yet)
    movedByMass: isValid ? (description.data?.moved_by_mass ?? null) : null,
    // (a description that failed: e.g. the server could not be reached)
    describeError: description.error,
  };
}

export type GalaxyDraft = ReturnType<typeof useGalaxyDraft>;
