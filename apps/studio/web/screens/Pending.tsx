// A screen not built yet: its title, and that it comes in a later step;
// of a block of the project (see PendingBlock), its head too (its name
// renamed in place, its menu: rename, delete).
import type { ReactNode } from 'react';
import { ProblemsProvider } from '../components/Problems';
import { useBlockHead } from '../shell/BlockMenu';
import { ScreenHead } from '../shell/ScreenHead';
import { useStudio } from '../studio';

export function Pending({ title, menu }: { title: ReactNode; menu?: ReactNode }) {
  return (
    <ProblemsProvider problems={[]}>
      <section className="screen">
        <ScreenHead title={title} menu={menu} />
        <div className="screen-body">
          <p className="note">This screen comes in a later step</p>
        </div>
      </section>
    </ProblemsProvider>
  );
}

// The screen to come of a block of a folder
export function PendingBlock({ folder, name }: { folder: string; name: string }) {
  const { project } = useStudio();
  const head = useBlockHead(project ?? '.', folder, name);
  return <Pending title={head.title} menu={head.menu} />;
}
