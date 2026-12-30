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
  // The name of the galaxy. The browser remembers for it what is unfolded.
  name: string;
  // The unfolded sections, by their keys (see folds.ts)
  open: OpenParts;
}

// The model of a galaxy, with a section for the galaxy as a whole, for each component and for each
// part of the mass. Any number of sections can be unfolded. The rows in a section are grouped in
// items that fold too, e.g. the frame and the velocity.
export function Model({ name, open, ...isolation }: ModelProps) {
  const { project, options, defs } = useGalaxySheet();
  const { room, keep } = useKeptInPlace();
  const folds = useModelFolds({ project, name, open, keep });
  // The options of a galaxy refer to parts of the same galaxy, never to pieces of the project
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
