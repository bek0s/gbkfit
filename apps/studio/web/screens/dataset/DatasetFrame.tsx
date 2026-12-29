import type { ReactNode } from 'react';
import type { Problem } from '@/shared/lib/problems';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import styles from './DatasetFrame.module.css';

// The frame of each screen of a dataset, with its problems
export const DatasetFrame = ({
  problems,
  children,
}: {
  problems: Problem[];
  children: ReactNode;
}) => (
  <ProblemsProvider problems={problems}>
    <ScreenFrame className={styles.screen}>{children}</ScreenFrame>
  </ProblemsProvider>
);
