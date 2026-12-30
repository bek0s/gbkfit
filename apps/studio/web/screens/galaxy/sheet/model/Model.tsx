import { namesOfParts } from '@/entities/galaxy/modelParts';
import { OptionsContext } from '@/features/options/context';
import type { OpenParts } from '@/features/parts/useOpenParts';
import { useKeptInPlace } from '@/shared/ui/hooks/useKeptInPlace';
import { useGalaxySheet } from '../context';
import type { Isolation } from './Component';
import { Components } from './Components';
import { FoldsContext, useModelFolds } from './folds';
import { GalaxySection } from './GalaxySection';
import { Mass } from './Mass';
import styles from './Model.module.css';

export interface ModelProps extends Isolation {
  // The name of the galaxy, which what is unfolded is remembered for
  name: string;
  // The pieces unfolded, by their keys (see folds.ts)
  open: OpenParts;
}

// The model of a galaxy: the galaxy as a whole, its mass and its components, each a
// piece. A click unfolds a piece, as many as wanted, and in it the items that it is
// of, e.g. its frame and its velocity.
export function Model({ name, open, ...isolation }: ModelProps) {
  const { project, options, defs } = useGalaxySheet();
  const { room, keep } = useKeptInPlace();
  const folds = useModelFolds({ project, name, open, keep });
  // Its options name parts of itself, and no pieces of the project
  const scope = { defs, pieces: {}, parts: namesOfParts(options), emptyNumber: 'auto' };
  return (
    <OptionsContext value={scope}>
      <FoldsContext value={folds}>
        <div className={styles.model}>
          <GalaxySection />
          <Mass />
          <Components {...isolation} />
          <div ref={room} aria-hidden />
        </div>
      </FoldsContext>
    </OptionsContext>
  );
}
