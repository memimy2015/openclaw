import crypto from "node:crypto";
import path from "node:path";
import type { StreamFn } from "@mariozechner/pi-agent-core";
import { resolveStateDir } from "../config/paths.js";
import { redactSensitiveText } from "../logging/redact.js";
import { createSubsystemLogger } from "../logging/subsystem.js";
import { resolveUserPath } from "../utils.js";
import { parseBooleanValue } from "../utils/boolean.js";
import { safeJsonStringify } from "../utils/safe-json.js";
import { redactImageDataForDiagnostics } from "./payload-redaction.js";
import { getQueuedFileWriter, type QueuedFileWriter } from "./queued-file-writer.js";

type LlmMessagesLogEvent = {
  ts: string;
  runId?: string;
  sessionId?: string;
  sessionKey?: string;
  provider?: string;
  modelId?: string;
  modelApi?: string | null;
  workspaceDir?: string;
  callModelApi?: string | null;
  callModelId?: string | null;
  systemPrompt?: string;
  messages?: unknown[];
  messagesDigest?: string;
};

type LlmMessagesLogConfig = {
  enabled: boolean;
  filePath: string;
};

type LlmMessagesLogWriter = QueuedFileWriter;

const writers = new Map<string, LlmMessagesLogWriter>();
const log = createSubsystemLogger("agent/llm-messages");

function resolveMessagesLogConfig(env: NodeJS.ProcessEnv): LlmMessagesLogConfig {
  const enabled = parseBooleanValue(env.OPENCLAW_LLM_MESSAGES_LOG) ?? false;
  const fileOverride = env.OPENCLAW_LLM_MESSAGES_LOG_FILE?.trim();
  const filePath = fileOverride
    ? resolveUserPath(fileOverride)
    : path.join(resolveStateDir(env), "logs", "llm-messages.jsonl");
  return { enabled, filePath };
}

function getWriter(filePath: string): LlmMessagesLogWriter {
  return getQueuedFileWriter(writers, filePath);
}

function digest(value: unknown): string | undefined {
  const serialized = safeJsonStringify(value);
  if (!serialized) {
    return undefined;
  }
  return crypto.createHash("sha256").update(serialized).digest("hex");
}

function redactValueForDiagnostics(value: unknown): unknown {
  const seen = new WeakSet<object>();

  const visit = (input: unknown): unknown => {
    if (typeof input === "string") {
      return redactSensitiveText(input);
    }
    if (Array.isArray(input)) {
      return input.map((entry) => visit(entry));
    }
    if (!input || typeof input !== "object") {
      return input;
    }
    if (seen.has(input)) {
      return "[Circular]";
    }
    seen.add(input);
    const record = input as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const [key, val] of Object.entries(record)) {
      out[key] = visit(val);
    }
    return out;
  };

  return visit(value);
}

function extractSystemPrompt(context: unknown): string | undefined {
  const ctx = context as Record<string, unknown> | null;
  if (!ctx) {
    return undefined;
  }
  const candidates = [ctx.systemPrompt, ctx.system, ctx.system_prompt];
  for (const candidate of candidates) {
    if (typeof candidate === "string" && candidate.trim().length > 0) {
      return candidate;
    }
  }
  return undefined;
}

export type LlmMessagesLogger = {
  enabled: true;
  wrapStreamFn: (streamFn: StreamFn) => StreamFn;
};

export function createLlmMessagesLogger(params: {
  env?: NodeJS.ProcessEnv;
  runId?: string;
  sessionId?: string;
  sessionKey?: string;
  provider?: string;
  modelId?: string;
  modelApi?: string | null;
  workspaceDir?: string;
  writer?: LlmMessagesLogWriter;
}): LlmMessagesLogger | null {
  const env = params.env ?? process.env;
  const cfg = resolveMessagesLogConfig(env);
  if (!cfg.enabled) {
    return null;
  }

  const writer = params.writer ?? getWriter(cfg.filePath);
  const base: Omit<LlmMessagesLogEvent, "ts"> = {
    runId: params.runId,
    sessionId: params.sessionId,
    sessionKey: params.sessionKey,
    provider: params.provider,
    modelId: params.modelId,
    modelApi: params.modelApi,
    workspaceDir: params.workspaceDir,
  };

  const record = (event: LlmMessagesLogEvent) => {
    const serialized = safeJsonStringify(event);
    if (!serialized) {
      return;
    }
    writer.write(`${serialized}\n`);
  };

  const wrapStreamFn: LlmMessagesLogger["wrapStreamFn"] = (streamFn) => {
    const wrapped: StreamFn = (model, context, options) => {
      const ctx = context as unknown as { messages?: unknown };
      const messages = ctx?.messages;
      const list = Array.isArray(messages) ? messages : undefined;
      const systemPrompt = extractSystemPrompt(context);
      const callModel = model as unknown as { api?: unknown; model?: unknown; id?: unknown };
      const callModelApi =
        typeof callModel?.api === "string" && callModel.api.trim().length > 0
          ? callModel.api
          : null;
      const callModelId =
        typeof callModel?.id === "string" && callModel.id.trim().length > 0
          ? callModel.id
          : typeof callModel?.model === "string" && callModel.model.trim().length > 0
            ? callModel.model
            : null;
      const redactedMessages = list
        ? (redactValueForDiagnostics(redactImageDataForDiagnostics(list)) as unknown[])
        : undefined;
      const redactedSystemPrompt =
        typeof systemPrompt === "string"
          ? (redactValueForDiagnostics(systemPrompt) as string)
          : undefined;

      record({
        ...base,
        ts: new Date().toISOString(),
        callModelApi,
        callModelId,
        systemPrompt: redactedSystemPrompt,
        messages: redactedMessages,
        messagesDigest: redactedMessages ? digest(redactedMessages) : undefined,
      });
      return streamFn(model, context, options);
    };
    return wrapped;
  };

  log.info("llm messages logger enabled", { filePath: writer.filePath });
  return { enabled: true, wrapStreamFn };
}
