// The two ways to add a data file to a project: import a file of the workspace, or upload a file of
// this computer. Both copy the file into the project. The caller places the actions, their status
// and their hidden elements, e.g. in a menu (see FileEditor).
import { useRef, useState, type ReactNode } from 'react';
import { useCopyDataFile } from '@/entities/dataset/files';
import { Failure, Note } from '@/shared/ui/state/Note';
import { FilePicker } from './FilePicker';

export interface FileSource {
  fromWorkspace: () => void;
  fromComputer: () => void;
  // The progress or the failure of a copy; null if there is none
  status: ReactNode;
  // The file input and the dialog, which the actions need in the page
  hidden: ReactNode;
}

// onFile: Take the path of the copy, once it is made. If several files are chosen in turn, only the
// last one counts.
// title: The title of the dialog, e.g. 'Choose data file'.
export function useFileSource(
  project: string,
  onFile: (path: string) => void,
  title = 'Choose file',
): FileSource {
  const [picking, setPicking] = useState(false);
  // The fraction of the file that is uploaded
  const [sent, setSent] = useState(0);
  const copying = useCopyDataFile(project, setSent);
  // The copy takes time, and the user can edit the dataset meanwhile. So the newest `onFile` is
  // called, not the one from the start of the copy.
  const latest = useRef(onFile);
  latest.current = onFile;
  const copy = (from: string | File) => {
    setSent(0);
    copying.mutate(from, { onSuccess: (file) => latest.current(file) });
  };
  const input = useRef<HTMLInputElement>(null);
  const status = copying.isPending ? (
    <Note inline>
      {copying.variables instanceof File
        ? `Uploading ${Math.round(100 * sent)}%`
        : 'Copying into the project…'}
    </Note>
  ) : copying.error ? (
    <Failure inline>{copying.error.message}</Failure>
  ) : null;
  const hidden = (
    <>
      {/* The file dialog of the browser offers these endings. It looks at the last ending only,
          e.g. .gz of .fits.gz. The server refuses a file that GBKFIT cannot read. */}
      <input
        ref={input}
        type="file"
        accept=".fits,.fit,.fts,.gz"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) copy(file);
        }}
      />
      {picking && (
        <FilePicker
          title={title}
          onClose={() => setPicking(false)}
          onChoose={(path) => {
            setPicking(false);
            copy(path);
          }}
        />
      )}
    </>
  );
  return {
    fromWorkspace: () => setPicking(true),
    fromComputer: () => input.current?.click(),
    status,
    hidden,
  };
}
