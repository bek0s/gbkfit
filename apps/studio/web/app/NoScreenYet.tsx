// A block of the project whose screen is not built yet: its head (its name
// renamed in place, its menu: rename, delete), and that its screen comes
// in a later step.
import { useStudio } from '@/entities/project/studio';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { ProblemsProvider } from '@/shared/ui/state/Problems';

export function PendingBlock({ folder, name }: { folder: string; name: string }) {
  const { project } = useStudio();
  const head = useBlockHead(project ?? '.', folder, name);
  return (
    <ProblemsProvider problems={[]}>
      <section className="screen">
        <ScreenHead title={head.title} menu={head.menu} />
        <div className="screen-body">
          <p className="note">This screen comes in a later step</p>
        </div>
      </section>
    </ProblemsProvider>
  );
}
