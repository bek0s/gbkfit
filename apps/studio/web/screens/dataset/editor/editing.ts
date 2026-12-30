import type { DatasetDraft } from '@/entities/dataset/draft';

// Where the edit of a dataset begins: its draft as it is saved, and as the editor shows it
// first
export interface Editing {
  saved: DatasetDraft;
  shown: DatasetDraft;
}
