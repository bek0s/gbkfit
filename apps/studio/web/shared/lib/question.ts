// A question that code asks the user and waits for, e.g. before it writes
// over something: a dialog of the page shows it while it is asked (one of
// each question), and answers it.
import { createStore, type Store } from './store';

interface Asked<Q, A> {
  question: Q;
  // (null: none, e.g. the dialog was closed)
  answer: (answer: A | null) => void;
}

interface Question<Q, A> {
  ask: (question: Q) => Promise<A | null>;
  // As it is asked now (null: it is not)
  asked: Store<Asked<Q, A> | null>;
}

export function createQuestion<Q, A>(): Question<Q, A> {
  const asked = createStore<Asked<Q, A> | null>(null);
  return {
    asked,
    ask: (question) =>
      new Promise((resolve) => {
        // (one asked before it is not answered)
        asked.get()?.answer(null);
        asked.set({
          question,
          answer: (answer) => {
            asked.set(null);
            resolve(answer);
          },
        });
      }),
  };
}
