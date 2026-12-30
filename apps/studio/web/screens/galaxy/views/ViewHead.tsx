import type { IDockviewPanelHeaderProps } from 'dockview-react';
import type { PointerEvent } from 'react';
import { isSame } from '@/shared/lib/same';
import { IconButton } from '@/shared/ui/button/IconButton';
import { Segments } from '@/shared/ui/field/Segments';
import { ClearIcon } from '@/shared/ui/icons/icons';
import { Caret, MaximizeSign, RestoreSign } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import { ToolMenu } from '@/shared/ui/view/ToolBar';
import { viewFormsOf, noteOf, shownOf, viewTitleOf, type Content } from './content';
import { useGalaxyViews } from './context';
import { PaneToolsPlace } from './paneTools';
import { keepLayout } from './useDock';
import { viewEntries } from './viewEntries';
import styles from './ViewHead.module.css';

// The head of a view: the menu of the contents, the forms of the current content, the tools of the
// content (see PaneTools), and the buttons that maximise and close the view
export function ViewHead({
  params,
  api,
  containerApi,
}: IDockviewPanelHeaderProps<{ view: Content }>) {
  const views = useGalaxyViews();
  const content = shownOf(params.view, views.seenBy);
  const isMaximized = api.isMaximized();
  const show = (next: Content) => {
    api.updateParameters({ view: next });
    api.setTitle(viewTitleOf(next));
    // The content of a view is stored with the arrangement, but Dockview reports no change of the
    // layout for it
    keepLayout(containerApi, views.layoutKey);
  };
  return (
    <div className={styles.head} data-max={isMaximized || undefined} onPointerDown={dragByRest}>
      <Menu
        label="What the view shows"
        width={340}
        entries={viewEntries(content, views, show)}
        target={
          <button type="button" className={styles.pick}>
            {viewTitleOf(content)}
            <Caret />
          </button>
        }
      />
      <small>{noteOf(content, views)}</small>
      <Forms content={content} onChange={show} />
      <span className={styles.tools}>
        <PaneToolsPlace pane={api.id} />
        <IconButton
          label={isMaximized ? 'Back to the views' : 'Maximise it'}
          pressed={isMaximized || undefined}
          onClick={() => (isMaximized ? api.exitMaximized() : api.maximize())}
        >
          {isMaximized ? <RestoreSign /> : <MaximizeSign />}
        </IconButton>
        <IconButton label="Close it" onClick={() => api.close()}>
          <ClearIcon />
        </IconButton>
      </span>
    </div>
  );
}

// Dockview drags a view by its head. A press on a button or a label must not start a drag.
const dragByRest = (event: PointerEvent) =>
  (event.target as HTMLElement).closest('button, label') && event.stopPropagation();

// The forms of the current content, side by side, or in a menu if the head is narrow
function Forms({ content, onChange }: { content: Content; onChange: (next: Content) => void }) {
  const forms = viewFormsOf(content);
  const current = forms.find((form) => isSame(form.content, content));
  if (current === undefined) return null;
  const label = 'What of it the view shows';
  return (
    <>
      <span className={styles.switches}>
        <Segments
          size="small"
          options={forms.map((form) => ({ value: form.label, label: form.label }))}
          value={current.label}
          onChange={(chosen) => onChange(forms.find((form) => form.label === chosen)!.content)}
          label={label}
        />
      </span>
      <span className={styles.switchMenu}>
        <ToolMenu
          side="end"
          label={label}
          text={current.label}
          width={160}
          entries={forms.map((form) => ({
            label: form.label,
            current: form === current,
            onClick: () => onChange(form.content),
          }))}
        />
      </span>
    </>
  );
}
