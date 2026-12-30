// A question that code asks the user and then waits for, e.g. before a file is overwritten. The
// page has one dialog for each such question. The dialog opens when the question is asked and gives
// back the user's answer.
import { createStore, type Store } from './store';

interface Asked<Q, A> {
  question: Q;
  // null if the dialog was closed without an answer
  answer: (answer: A | null) => void;
}

interface Question<Q, A> {
  ask: (question: Q) => Promise<A | null>;
  // The question that is open now; null if none is
  asked: Store<Asked<Q, A> | null>;
}

export function createQuestion<Q, A>(): Question<Q, A> {
  const asked = createStore<Asked<Q, A> | null>(null);
  return {
    asked,
    ask: (question) =>
      new Promise((resolve) => {
        // A question that is still open is closed without an answer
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
