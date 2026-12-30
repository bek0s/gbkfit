// A number typed in a box: null if it is blank, NaN if it is not a number
export function typedNumber(text: string): number | null {
  return text.trim() === '' ? null : Number(text);
}

export function integerOf(text: string): number | null {
  const number = typedNumber(text);
  return number === null ? null : Math.round(number);
}
