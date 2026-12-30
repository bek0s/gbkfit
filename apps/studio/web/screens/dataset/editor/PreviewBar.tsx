import { Button } from '@/shared/ui/button/Button';
import styles from './PreviewBar.module.css';
import type { Editor, PreviewStatus } from './useEditor';

const STATUS: Record<PreviewStatus, string> = {
  none: '',
  running: 'Preparing…',
  ready: 'Preview of these edits',
  stale: 'Preview of earlier edits',
  failed: 'Preview failed',
  gone: 'Preview removed',
};

// The line below the edits. It has the status of the preview, and the button that prepares the
// files or shows them.
export function PreviewBar({
  editor: { request, preview },
  onShow,
}: {
  editor: Editor;
  onShow: () => void;
}) {
  const { status, prepare } = preview;
  return (
    <div className={styles.preview}>
      <span>{STATUS[status]}</span>
      {status === 'ready' ? (
        <Button title="Shows the prepared files" onClick={onShow}>
          Show
        </Button>
      ) : (
        <Button
          title="Makes the prepared files, to look at; Save keeps them"
          disabled={request === null || status === 'running'}
          onClick={() => request && prepare(request, true)}
        >
          {status === 'stale' || status === 'gone' ? 'Preview again' : 'Preview'}
        </Button>
      )}
    </div>
  );
}
