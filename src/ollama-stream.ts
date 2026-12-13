export type OllamaStreamToken = {
  message?: {
    content?: string;
    thinking?: string;
  };
  error?: string;
  done?: boolean;
};

export async function readOllamaStream(
  response: Response,
  onToken: (token: string) => void,
): Promise<string> {
  if (!response.body) {
    throw new Error("Ollama returned an empty response stream.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let fullReply = "";

  const consumeLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;

    let data: OllamaStreamToken;
    try {
      data = JSON.parse(trimmed) as OllamaStreamToken;
    } catch {
      throw new Error("Ollama returned an invalid streaming response.");
    }

    if (data.error) throw new Error(data.error);

    // Deliberate reasoning is never displayed or stored; only final content is used.
    const token = data.message?.content ?? "";
    if (token) {
      fullReply += token;
      onToken(token);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) consumeLine(line);
    }

    buffer += decoder.decode();
    if (buffer.trim()) consumeLine(buffer);
  } finally {
    reader.releaseLock();
  }

  return fullReply;
}
