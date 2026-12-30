// A function that tells whether a text has every word of a query, in any order and case
export function searchOf(query: string): (text: string) => boolean {
  const words = query.trim().toLowerCase().split(/\s+/);
  return (text) => {
    const lower = text.toLowerCase();
    return words.every((word) => lower.includes(word));
  };
}
