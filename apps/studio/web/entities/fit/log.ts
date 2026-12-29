// The log of a run (see the library's logging), read as lines: of each,
// its time, its level, its message (with the lines after it that have no
// head of their own, e.g. of a table), and where it comes from. The head
// of a line is 'date time:process:thread:LEVEL:module:function:line:'.
interface LogLine {
  time: string;
  level: string;
  message: string;
  from: string;
}

const HEAD =
  /^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+:([^:]*:[^:]*):(DEBUG|INFO|WARNING|ERROR|CRITICAL):([^:]*:[^:]*:\d+):(.*)$/;

export function logLines(text: string): LogLine[] {
  const lines: LogLine[] = [];
  for (const line of text.replace(/\n+$/, '').split('\n')) {
    const [, at, process, level, from, message] = HEAD.exec(line) ?? [];
    const last = lines.at(-1);
    if (at !== undefined)
      lines.push({
        time: at.split(' ')[1],
        level: level.toLowerCase(),
        message,
        from: `${at} · ${process} · ${from}`,
      });
    else if (last) last.message += `\n${line}`;
    else if (line) lines.push({ time: '', level: '', message: line, from: '' });
  }
  return lines;
}
