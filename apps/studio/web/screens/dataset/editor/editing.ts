import type { DatasetDraft } from '@/entities/dataset/draft';

// The start of an edit of a dataset: the draft of the saved dataset, and the draft that the editor
// shows first. They differ if edits were made while the dataset was saved.
export interface Editing {
  saved: DatasetDraft;
  shown: DatasetDraft;
}
