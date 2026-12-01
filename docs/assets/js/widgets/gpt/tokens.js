// How a character is shown in a label: a space is ␣ and a newline is ↵ (DEVELOPMENT.md section 8).

const MARKS = { ' ': '␣', '\n': '↵', '\t': '⇥', '\r': '↵' };

export const mark = (ch) => MARKS[ch] ?? ch;
export const marks = (chars) => Array.from(chars, mark);
