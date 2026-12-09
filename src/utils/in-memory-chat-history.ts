import { HumanMessage, AIMessage, type BaseMessage } from '@langchain/core/messages';
import { callLlm, DEFAULT_MODEL, getFastModel } from '../model/llm.js';
import { resolveProvider } from '../providers.js';

const DEFAULT_HISTORY_LIMIT = 10;
const FULL_ANSWER_TURNS = 3;

/**
 * Represents a single conversation turn (query + answer + summary)
 */
export interface Message {
  id: number;
  query: string;
  answer: string | null;   // null until answer completes
  summary: string | null;  // LLM-generated summary, null until answer arrives
  toolDigest?: string;     // Compact record of the tool results behind the answer
}

/** One tool call made while answering a turn. */
export interface TurnToolCall {
  tool: string;
  args: Record<string, unknown>;
  result: string;
}

const TOOL_DIGEST_RESULT_CHARS = 1200;
const TOOL_DIGEST_TOTAL_CHARS = 5000;

/**
 * Build a compact, size-capped record of a turn's tool results. It is replayed
 * with the answer on later turns so follow-up questions can use data that was
 * already retrieved instead of re-fetching it (or denying it was fetched).
 */
export function buildToolDigest(toolCalls: TurnToolCall[]): string | undefined {
  const lines: string[] = [];
  let total = 0;
  for (const call of toolCalls) {
    const args = JSON.stringify(call.args).slice(0, 200);
    const result = call.result.length > TOOL_DIGEST_RESULT_CHARS
      ? `${call.result.slice(0, TOOL_DIGEST_RESULT_CHARS)}… [truncated]`
      : call.result;
    const line = `- ${call.tool}(${args}) → ${result}`;
    if (total + line.length > TOOL_DIGEST_TOTAL_CHARS) {
      lines.push('- [further tool results omitted]');
      break;
    }
    lines.push(line);
    total += line.length;
  }
  return lines.length > 0 ? lines.join('\n') : undefined;
}

/**
 * System prompt for generating message summaries
 */
const MESSAGE_SUMMARY_SYSTEM_PROMPT = `You are a concise summarizer. Generate brief summaries of conversation answers.
Keep summaries to 1-2 sentences that capture the key information.`;

/**
 * Manages in-memory conversation history for multi-turn conversations.
 * Stores user queries, final answers, and LLM-generated summaries.
 */
export class InMemoryChatHistory {
  private messages: Message[] = [];
  private model: string;
  private readonly maxTurns: number;

  constructor(model: string = DEFAULT_MODEL, maxTurns: number = DEFAULT_HISTORY_LIMIT) {
    this.model = model;
    this.maxTurns = maxTurns;
  }

  /**
   * Updates the model used for LLM calls (e.g., when user switches models)
   */
  setModel(model: string): void {
    this.model = model;
  }

  /**
   * Generates a brief summary of an answer for later context injection
   */
  private async generateSummary(query: string, answer: string): Promise<string> {
    const answerPreview = answer.slice(0, 1500);

    const prompt = `Query: "${query}"
Answer: "${answerPreview}"

Generate a brief 1-2 sentence summary of this answer.`;

    try {
      const { response } = await callLlm(prompt, {
        systemPrompt: MESSAGE_SUMMARY_SYSTEM_PROMPT,
        // A 1-2 sentence summary doesn't need the main model.
        model: getFastModel(resolveProvider(this.model).id, this.model),
      });
      return typeof response === 'string' ? response.trim() : String(response).trim();
    } catch {
      return `Answer to: ${query.slice(0, 100)}`;
    }
  }

  /**
   * Saves a new user query to history immediately (before answer is available).
   */
  saveUserQuery(query: string): void {
    this.messages.push({
      id: this.messages.length,
      query,
      answer: null,
      summary: null,
    });
  }

  /**
   * Saves the answer to the most recent message and generates a summary.
   */
  async saveAnswer(answer: string, toolCalls: TurnToolCall[] = []): Promise<void> {
    const lastMessage = this.messages[this.messages.length - 1];
    if (!lastMessage || lastMessage.answer !== null) {
      return;
    }

    lastMessage.answer = answer;
    lastMessage.toolDigest = buildToolDigest(toolCalls);
    lastMessage.summary = await this.generateSummary(lastMessage.query, answer);
  }

  /**
   * Returns all messages
   */
  getMessages(): Message[] {
    return [...this.messages];
  }

  /**
   * Returns recent completed turns as proper LangChain BaseMessage objects.
   * Recent turns get full answers; older turns get summaries.
   */
  getRecentTurnsAsMessages(limit: number = this.maxTurns): BaseMessage[] {
    const boundedLimit = Math.max(0, limit);
    if (boundedLimit === 0) {
      return [];
    }

    const completedMessages = this.messages.filter((message) => message.answer !== null);
    const recentMessages = completedMessages.slice(-boundedLimit);

    return recentMessages.flatMap((message, index) => {
      const isRecentTurn = index >= recentMessages.length - FULL_ANSWER_TURNS;
      const baseContent = isRecentTurn
        ? message.answer
        : (message.summary ?? message.answer);
      // Recent turns also carry the tool results behind the answer.
      const assistantContent = isRecentTurn && message.toolDigest
        ? `${baseContent ?? ''}\n\n[Tool results retrieved for this answer — not shown to the user]\n${message.toolDigest}`
        : baseContent;

      return [
        new HumanMessage(message.query),
        new AIMessage(assistantContent ?? ''),
      ];
    });
  }

  /**
   * Returns true if there are any messages
   */
  hasMessages(): boolean {
    return this.messages.length > 0;
  }

  /**
   * Removes the last message from history.
   * Used to prune HEARTBEAT_OK turns that add no conversational value.
   */
  pruneLastTurn(): void {
    if (this.messages.length > 0) {
      this.messages.pop();
    }
  }

  /**
   * Clears all messages
   */
  clear(): void {
    this.messages = [];
  }
}
