import { describe, expect, it } from "vitest";
import { stream as streamResponses } from "../src/api/openai-responses.ts";
import { convertResponsesMessages } from "../src/api/openai-responses-shared.ts";
import { getModel, normalizeContext } from "../src/compat.ts";
import type { AssistantMessage, Model, ToolResultMessage, TranscriptContext, Usage } from "../src/types.ts";

const usage: Usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function toolResult(toolCallId: string, toolName: string): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId,
		toolName,
		content: [{ type: "text", text: "ok" }],
		isError: false,
		timestamp: Date.now(),
	};
}

async function capturePayload(model: Model<"openai-responses">, context: TranscriptContext): Promise<unknown> {
	let payload: unknown;
	await streamResponses(model, context, {
		apiKey: "sk-test",
		onPayload(value) {
			payload = value;
			throw new Error("payload captured");
		},
	}).result();
	return payload;
}

describe("OpenAI Responses tool call replay", () => {
	it.each([
		{ provider: "deepseek", baseUrl: "https://proxy.example/v1", grouped: true },
		{ provider: "custom", baseUrl: "https://api.deepseek.com/v1", grouped: true },
		{ provider: "openai", baseUrl: "https://api.openai.com/v1", grouped: false },
	])(
		"replays a Gemini tool batch in the order accepted by $provider at $baseUrl",
		async ({ provider, baseUrl, grouped }) => {
			const model = { ...getModel("openai", "gpt-5.4"), provider, baseUrl };
			const context = normalizeContext({
				messages: [
					{ role: "user", content: "Inspect the workspace.", timestamp: 1 },
					{
						role: "assistant",
						api: "google-generative-ai",
						provider: "google",
						model: "gemini-4-neon",
						content: [
							{ type: "thinking", thinking: "Inspect the files." },
							{ type: "toolCall", id: "call_read", name: "read", arguments: { path: "a" } },
							{ type: "toolCall", id: "call_ls", name: "ls", arguments: {} },
							{ type: "text", text: "Checking the files." },
						],
						usage,
						stopReason: "toolUse",
						timestamp: 2,
					},
					toolResult("call_read", "read"),
					toolResult("call_ls", "ls"),
				],
			});
			const payload = await capturePayload(model, context);

			const read = { type: "function_call", call_id: "call_read", name: "read", arguments: '{"path":"a"}' };
			const ls = { type: "function_call", call_id: "call_ls", name: "ls", arguments: "{}" };
			const text = {
				type: "message",
				role: "assistant",
				content: [{ type: "output_text", text: "Checking the files." }],
			};
			expect(payload).toMatchObject({
				input: [
					{ role: "user" },
					...(grouped ? [text, read, ls] : [read, ls, text]),
					{ type: "function_call_output", call_id: "call_read", output: "ok" },
					{ type: "function_call_output", call_id: "call_ls", output: "ok" },
				],
			});
		},
	);

	it.each([false, true])(
		"preserves native DeepSeek reasoning on replay (trailing text: %s)",
		async (hasTrailingText) => {
			const model = {
				...getModel("openai", "gpt-5.4"),
				provider: "deepseek",
				id: "deepseek-flash",
				baseUrl: "https://api.deepseek.com",
			};
			const reasoning = {
				type: "reasoning",
				id: "rs_1",
				content: [{ type: "reasoning_text", text: "Check the file." }],
			};
			const context = normalizeContext({
				messages: [
					{
						role: "assistant",
						api: model.api,
						provider: model.provider,
						model: model.id,
						content: [
							{ type: "toolCall", id: "call_read", name: "read", arguments: { path: "a" } },
							{ type: "thinking", thinking: "Check the file.", thinkingSignature: JSON.stringify(reasoning) },
							...(hasTrailingText ? [{ type: "text" as const, text: "Checking the file." }] : []),
						],
						usage,
						stopReason: "toolUse",
						timestamp: 1,
					},
					toolResult("call_read", "read"),
				],
			});

			const call = { type: "function_call", call_id: "call_read" };
			const text = {
				type: "message",
				role: "assistant",
				content: [{ type: "output_text", text: "Checking the file." }],
			};
			expect(await capturePayload(model, context)).toMatchObject({
				input: [
					...(hasTrailingText ? [reasoning, text, call] : [call, reasoning]),
					{ type: "function_call_output", call_id: "call_read" },
				],
			});
		},
	);

	// #12367: OpenAI returns tool calls with status "completed". Replaying them without it changes the input
	// before later reasoning items, which GPT-6.2 then drops as prefix_mismatch once a Codex WebSocket
	// continuation ends and the full input is sent again.
	it("replays Codex tool calls in their original positions with the status the API returned", () => {
		const model = getModel("openai-codex", "gpt-6.2-sol");
		const assistant: AssistantMessage = {
			role: "assistant",
			content: [
				{ type: "toolCall", id: "call_1|fc_1", name: "read", arguments: { path: "calc.py" } },
				{ type: "text", text: "Checking the calculation." },
				{ type: "toolCall", id: "call_2|ctc_2", name: "codemode", arguments: { code: "text(1)" } },
			],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage,
			stopReason: "toolUse",
			timestamp: Date.now(),
		};
		const context = normalizeContext({
			messages: [
				{ role: "user", content: "Use the tools.", timestamp: Date.now() },
				assistant,
				toolResult("call_1|fc_1", "read"),
				toolResult("call_2|ctc_2", "codemode"),
			],
		});

		const input = convertResponsesMessages(model, context, new Set(["openai-codex"]), {
			grammarToolInputProperties: new Map([["codemode", "code"]]),
		});

		expect(input[1]).toEqual({
			type: "function_call",
			id: "fc_1",
			call_id: "call_1",
			name: "read",
			arguments: '{"path":"calc.py"}',
			status: "completed",
		});
		expect(input[2]).toMatchObject({
			type: "message",
			role: "assistant",
			content: [{ type: "output_text", text: "Checking the calculation." }],
		});
		expect(input[3]).toEqual({
			type: "custom_tool_call",
			id: "ctc_2",
			call_id: "call_2",
			name: "codemode",
			input: "text(1)",
			status: "completed",
		});
	});
});
