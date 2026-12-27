// A dialog to choose a file of data in a folder of the workspace, whose
// folders are browsed but never above it; only the files of data that
// GBKFIT reads are shown (as the server marks them).
import { useState } from 'react';
import { useFolder } from '../api/queries';
import { sizeText } from './format';
import { NavItem } from './ui/basics';
import { Dialog } from './ui/overlays';

// A path of the workspace joined to a name in it ('.': the workspace)
export function joinPath(folder: string, name: string): string {
  return folder === '.' ? name : `${folder}/${name}`;
}

function parentOf(path: string): string {
  return path.split('/').slice(0, -1).join('/') || '.';
}

export function FilePicker({
  title,
  root,
  label,
  onChoose,
  onClose,
}: {
  title: string;
  // The folder, and its name as the dialog shows it
  root: string;
  label: string;
  onChoose: (path: string) => void;
  onClose: () => void;
}) {
  const [folder, setFolder] = useState(root);
  const listing = useFolder(folder);
  const files = (listing.data?.files ?? []).filter((file) => file.data);
  const inside = folder === root ? '' : folder.slice(root === '.' ? 0 : root.length + 1);
  return (
    <Dialog title={title} onClose={onClose}>
      <div className="picker-path">{`${label}/${inside}`}</div>
      <div className="dialog-list">
        {folder !== root && <NavItem mono label=".." onClick={() => setFolder(parentOf(folder))} />}
        {listing.data?.folders.map((name) => (
          <NavItem key={name} mono label={`${name}/`} onClick={() => setFolder(joinPath(folder, name))} />
        ))}
        {files.map((file) => (
          <NavItem
            key={file.name}
            mono
            label={file.name}
            right={<small className="picker-size">{sizeText(file.size)}</small>}
            onClick={() => onChoose(joinPath(folder, file.name))}
          />
        ))}
        {listing.error && <p className="note">Nothing here yet.</p>}
        {listing.data && listing.data.folders.length + files.length === 0 && (
          <p className="note">No files of data here (FITS).</p>
        )}
      </div>
    </Dialog>
  );
}
