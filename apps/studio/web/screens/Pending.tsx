// A screen not built yet: its title, and that it comes in a later step;
// of a block of the project (see PendingBlock), its head too (its name
// renamed in place, its menu: rename, delete).
import type { ReactNode } from 'react';
import { useBlockHead } from '../shell/BlockMenu';
import { ScreenHead } from '../shell/ScreenHead';
import { kindOf, type SectionKey } from '../shell/sections';
import { useStudio } from '../studio';

// (up: the section whose overview it goes back to, if any)
export function Pending({ eyebrow, title, up, menu }: { eyebrow: string; title: ReactNode; up?: SectionKey; menu?: ReactNode }) {
  return (
    <section className="screen">
      <ScreenHead eyebrow={eyebrow} up={up} tags={up ? [eyebrow] : []} title={title}>
        {menu}
      </ScreenHead>
      <div className="screen-body">
        <p className="note">This screen comes in a later step.</p>
      </div>
    </section>
  );
}

// The screen to come of a block of a folder
export function PendingBlock({ folder, name, up }: { folder: string; name: string; up?: SectionKey }) {
  const { project } = useStudio();
  const head = useBlockHead(project ?? '.', folder, name);
  return <Pending eyebrow={kindOf(folder)} title={head.title} menu={head.menu} up={up} />;
}
