// A dialog to choose a file of data of the workspace, whose folders are
// browsed but never above it, from the folder where one was chosen last;
// only the files of data that GBKFIT reads are shown (as the server marks
// them).
import { useFolder } from '@/shared/api/queries';
import { ofWorkspace } from '@/shared/api/workspace';
import { sizeText } from '@/shared/lib/format';
import { useRemembered } from '@/shared/lib/remember';
import { Button } from '@/shared/ui/button/Button';
import { NavItem } from '@/shared/ui/list/NavItem';
import { Dialog, DialogActions } from '@/shared/ui/overlay/Dialog';
import { Note } from '@/shared/ui/state/Note';
import styles from './FilePicker.module.css';

const WORKSPACE = '.';

// A path of the workspace joined to a name in it ('.': the workspace)
export function joinPath(folder: string, name: string): string {
  return folder === WORKSPACE ? name : `${folder}/${name}`;
}

function parentOf(path: string): string {
  return path.split('/').slice(0, -1).join('/') || WORKSPACE;
}

export function FilePicker({
  title,
  onChoose,
  onClose,
}: {
  title: string;
  onChoose: (path: string) => void;
  onClose: () => void;
}) {
  const [folder, setFolder] = useRemembered(ofWorkspace('files-folder'), WORKSPACE);
  const listing = useFolder(folder);
  const files = (listing.data?.files ?? []).filter((file) => file.data);
  return (
    <Dialog title={title} onClose={onClose}>
      <div className={styles.path}>
        {folder === WORKSPACE ? 'Workspace/' : `Workspace/${folder}/`}
      </div>
      <div className={styles.list}>
        {folder !== WORKSPACE && (
          <NavItem mono label=".." onClick={() => setFolder(parentOf(folder))} />
        )}
        {listing.data?.folders.map((name) => (
          <NavItem
            key={name}
            mono
            label={`${name}/`}
            onClick={() => setFolder(joinPath(folder, name))}
          />
        ))}
        {files.map((file) => (
          <NavItem
            key={file.name}
            mono
            label={file.name}
            note={sizeText(file.size)}
            onClick={() => onChoose(joinPath(folder, file.name))}
          />
        ))}
        {listing.error && <Note>{listing.error.message}</Note>}
        {listing.data && files.length === 0 && <Note>No FITS files here</Note>}
      </div>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
      </DialogActions>
    </Dialog>
  );
}
