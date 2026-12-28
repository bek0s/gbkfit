// A block of the project whose screen is not built yet: its head (its name
// renamed in place, its menu: rename, delete), and that its screen comes
// in a later step.
import { ProblemsProvider } from '../components/Problems';
import { useBlockHead } from '../shell/BlockMenu';
import { ScreenHead } from '../shell/ScreenHead';
import { useStudio } from '../studio';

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
