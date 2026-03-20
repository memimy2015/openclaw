import crypto from "node:crypto";
import type { StreamFn } from "@mariozechner/pi-agent-core";
import { describe, expect, it } from "vitest";
import { createLlmMessagesLogger } from "../src/agents/llm-messages-log.js";

describe("createLlmMessagesLogger", () => {
  it("returns null when disabled", () => {
    const logger = createLlmMessagesLogger({ env: {} });
    expect(logger).toBeNull();
  });

  it("records redacted messages for each outbound stream call", async () => {
    const lines: string[] = [];
    const logger = createLlmMessagesLogger({
      env: { OPENCLAW_LLM_MESSAGES_LOG: "1" },
      writer: {
        filePath: "memory",
        write: (line) => lines.push(line),
      },
    });
    expect(logger).not.toBeNull();

    const secret = "sk-1234567890abcdefghijklmnop";
    const imageData = "QUJDRA==";
    const streamFn: StreamFn = ((_, __, options) => {
      options?.onPayload?.({ ok: true }, {} as never);
      return {} as never;
    }) as StreamFn;

    const wrapped = logger?.wrapStreamFn(streamFn);
    await wrapped?.(
      { api: "openai", id: "gpt-4o-mini" } as never,
      {
        systemPrompt: `use token ${secret}`,
        messages: [
          { role: "user", content: `hello ${secret}` },
          {
            role: "user",
            content: [
              {
                type: "image",
                source: { type: "base64", media_type: "image/png", data: imageData },
              },
            ],
          },
        ],
      } as never,
      {},
    );

    const event = JSON.parse(lines[0]?.trim() ?? "{}") as Record<string, unknown>;
    const systemPrompt = typeof event.systemPrompt === "string" ? event.systemPrompt : "";
    const messages = (event.messages ?? []) as Array<Record<string, unknown>>;
    expect(systemPrompt).not.toContain(secret);
    const firstContent = messages[0]?.content;
    const firstContentText =
      typeof firstContent === "string" ? firstContent : JSON.stringify(firstContent ?? "");
    expect(firstContentText).not.toContain(secret);

    const source = (((messages[1]?.content as Array<Record<string, unknown>> | undefined) ?? [])[0]
      ?.source ?? {}) as Record<string, unknown>;
    expect(source.data).toBe("<redacted>");
    expect(source.bytes).toBe(4);
    expect(source.sha256).toBe(crypto.createHash("sha256").update(imageData).digest("hex"));
  });
});
