// The fits of a project, and the fitters that they can share. Each has a tab with its number. The
// page remembers which tab is open.
import { overviewOf } from '@/entities/location/navigation';
import { go, usePageLocation, useProjectPath } from '@/entities/location/pageLocation';
import { useProject } from '@/entities/project/queries';
import { FitTable } from '@/features/fits/FitTable';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import { Tabs } from '@/shared/ui/view/Tabs';
import { ViewBar } from '@/shared/ui/view/ViewTabs';
import { FitterTable } from './FitterTable';

// The two folders of the section, a tab each
type Folder = 'setups' | 'fitters';

const TABS: { key: Folder; title: string }[] = [
  { key: 'setups', title: 'Fits' },
  { key: 'fitters', title: 'Fitters' },
];

export function FitsOverview() {
  const project = useProjectPath();
  const { screen } = usePageLocation();
  const info = useProject(project).data;
  const names = info?.names ?? {};
  const tab =
    TABS.find((each) => screen.kind === 'section' && each.key === screen.folder) ?? TABS[0];
  return (
    <ScreenFrame>
      <ViewBar>
        <Tabs
          label="What the section lists"
          items={TABS.map(({ key, title }) => ({
            value: key,
            label: title,
            count: (names[key] ?? []).length,
          }))}
          value={tab.key}
          onChange={(folder) => go(overviewOf(folder))}
        />
      </ViewBar>
      {tab.key === 'setups' ? (
        <FitTable project={project} fits={names.setups ?? []} />
      ) : (
        <FitterTable project={project} names={names.fitters ?? []} />
      )}
    </ScreenFrame>
  );
}
