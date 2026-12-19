// Server-sent events from a fetch response, without a package.
export type ServerEvent = {
  event: string; data: unknown; id?: string;
};

export async function* events(
  response: Response,
): AsyncGenerator<ServerEvent> {
  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }
  const text = response.body.pipeThrough(new TextDecoderStream());
  let buffer = "";
  for await (const piece of text) {
    buffer = (buffer + piece).replaceAll("\r\n", "\n");
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {   // block ends
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const found: ServerEvent = { event: "message", data: null };
      const data: string[] = [];
      for (const line of block.split("\n")) {  // ":" = comment
        const colon = line.indexOf(":");
        const field = line.slice(0, colon);
        const value = line.slice(colon + 1).trim();
        if (field === "event") found.event = value;
        if (field === "data") data.push(value);
        if (field === "id") found.id = value;
      }
      if (data.length > 0) {                       // else a ping
        found.data = JSON.parse(data.join("\n"));
        yield found;
      }
    }
  }
}
