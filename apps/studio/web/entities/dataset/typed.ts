// A number typed in a box: null if it is blank, NaN if it is not a number
export function numberOf(text: string): number | null {
  return text.trim() === '' ? null : Number(text);
}

export function integerOf(text: string): number | null {
  const number = numberOf(text);
  return number === null ? null : Math.round(number);
}
