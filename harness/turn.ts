import {
  experimental_createSteering,
  type Experimental_Steering,
  type FinishReason,
  type ModelMessage,
  stepCountIs,
  type StopCondition,
  streamText,
  type TextStreamPart,
  type ToolSet,
} from 'ai'
import { z } from 'zod'
import type { Activity, Entry } from '../shared/bridge'
import type { Trace } from '../shared/debug'
import { askFromTool } from '../shared/decisions'
import { strings } from '../shared/strings'
import { chatAction } from './chatAction'
import { describeError } from './describeError'
import { lookupReply } from './lookupReply'
import type { RunModel } from './runModel'
import type { Store } from './store'
import { sessionHeaders } from './sessionHeaders'
import { taskReceipts } from './taskReceipts'
import { endTrace, startTrace, type TraceStart, traceWith } from './trace'
import { usageOf } from './usage'

interface TurnOptions {
  store: Store
  botId: string
  transcriptId: string
  runId: string // what the 用量 page counts as one chat turn or task
  model: RunModel
  system: string
  messages: ModelMessage[]
  tools: ToolSet
  inputs?: Entry[]
  isCurrent?: () => boolean
  mobileChatReply?: (text: string, delta?: string) => string
  steering?: Experimental_Steering
  requiredAsk?: {
    reminder: string
    missing: string
    receipt?: () => string | undefined
    accepts?: (name: string, output: unknown) => boolean
  }
  maxSteps: number
  silenceSeconds: number // the model sending nothing for this long ends the run with an error
  abortSignal?: AbortSignal // ends the run at once, tool calls under way included: a task stopped or timed out
  stopSignal?: AbortSignal // the user stopped the reply: it ends once the tool calls under way have recorded their results
  onStreaming?: (text: string) => void
  onEntry?: (entry: Entry) => void
  onActivity?: (activity: Activity) => void
  onPart?: (part: TextStreamPart<ToolSet>) => void // every part of the stream as it comes, before it is recorded
  trace: TraceStart
  onTrace: (trace: Trace) => void // at the start, after every recorded part but the streamed text, and at the end
}

interface Paragraph {
  seq: number
  text: string
}

/**
 * One model run with tools: each paragraph it writes and each tool result is recorded in the transcript.
 * `closing` is the last paragraph written after the last tool result, which a task hands back as its conclusion.
 * `finishReason` is 'tool-calls' when the step limit cut it off mid-work, undefined when it was aborted.
 */
export async function runTurn(
  options: TurnOptions,
): Promise<{ closing?: Paragraph; finishReason?: FinishReason; canReviewTask?: boolean }> {
  const { store, transcriptId, onStreaming = () => {}, onEntry = () => {}, onActivity = () => {} } = options
  let closing: Paragraph | undefined
  let finishReason: FinishReason | undefined
  const lookup = () => {
    if (finishReason !== 'stop' || halt.signal.aborted || failure || !options.isCurrent?.() || !options.inputs) return
    return lookupReply(store, options.botId, options.inputs)
  }
  const receipts =
    transcriptId === options.botId && !options.mobileChatReply && !options.requiredAsk
      ? taskReceipts(options.botId, store, options.inputs, options.isCurrent ? lookup : undefined)
      : undefined
  const action = receipts && !options.steering ? chatAction(options) : undefined
  let streamed = ''
  let requestId: string | undefined
  const hasBot = () => Boolean(store.get().bots[options.botId])
  const flush = () => {
    const text = (
      receipts?.checked(action?.checked(streamed) ?? streamed) ??
      options.mobileChatReply?.(streamed) ??
      streamed
    ).trim()
    streamed = ''
    onStreaming('')
    if (!text || !hasBot()) return
    const model = options.model.name()
    const fallbackFrom = options.model.fallbackFrom()
    const entry = store.append(transcriptId, {
      kind: 'bot',
      text,
      model,
      ...(options.mobileChatReply && { isMobileChat: true as const }),
      ...(fallbackFrom ? { fallbackFrom } : {}),
      ...(requestId ? { requestId } : {}),
    })
    closing = { seq: entry.seq, text }
    onEntry(entry)
  }
  const recordTool = (name: string, input: unknown, output: unknown) => {
    closing = undefined
    if (!hasBot()) return
    const entry = store.append(transcriptId, { kind: 'tool', name, input, output })
    action?.record(entry)
    receipts?.record(entry)
    onEntry(entry)
  }
  let trace = startTrace(transcriptId, options.maxSteps, options.trace, Date.now())
  let failure: string | null = null
  options.onTrace(trace)
  const silenceMs = options.silenceSeconds * 1000
  const halt = new AbortController() // ends a stopped reply once no tool call is under way
  const toolCallsUnderWay = new Set<string>()
  const haltIfIdle = () => {
    if (options.stopSignal?.aborted && toolCallsUnderWay.size === 0) halt.abort()
  }
  options.stopSignal?.addEventListener('abort', haltIfIdle, { once: true })
  try {
    if (action?.localReply && hasBot()) {
      finishReason = 'stop'
      onEntry(store.append(transcriptId, { kind: 'bot', text: action.localReply }))
      return { finishReason }
    }
    const stopWhen: StopCondition<ToolSet>[] = [stepCountIs(options.maxSteps)]
    if (action?.steering) stopWhen.push(action.isSettled)
    let steering = options.steering
    let hasAsk = false
    if (options.requiredAsk) {
      steering = experimental_createSteering()
      void steering.queue(options.requiredAsk.reminder)
      stopWhen.push(({ steps }) => {
        const accepts = options.requiredAsk?.accepts
        hasAsk = steps[steps.length - 1].toolResults.some(({ toolName, output }) => {
          if (!accepts || toolName === 'ask_user') return askFromTool(toolName, output)
          return accepts(toolName, output)
        })
        return hasAsk
      })
    }
    const result = streamText({
      model: options.model.model,
      system: options.system,
      messages: options.messages,
      tools: action?.tools ?? options.tools,
      experimental_steering: steering ?? action?.steering,
      prepareStep: action?.prepareStep,
      onStepEnd: action?.onStepEnd,
      stopWhen,
      abortSignal: options.abortSignal ? AbortSignal.any([options.abortSignal, halt.signal]) : halt.signal,
      timeout: { firstChunkMs: silenceMs, chunkMs: silenceMs },
      headers: sessionHeaders(transcriptId),
      include: { rawChunks: true },
      onError: () => {}, // The SDK would log the entire request before fullStream delivers the same error.
    })
    for await (const raw of result.fullStream) {
      const part =
        raw.type === 'finish' && (hasAsk || action?.isSettled()) && raw.finishReason === 'tool-calls'
          ? { ...raw, finishReason: 'stop' as const }
          : raw
      options.onPart?.(part)
      const next = traceWith(trace, part, Date.now())
      if (next !== trace && part.type !== 'text-delta') options.onTrace(next)
      trace = next
      switch (part.type) {
        case 'steering-message':
          closing = undefined
          break
        case 'start-step':
          requestId = undefined
          break
        case 'raw':
          requestId ??= ResponseChunk.safeParse(part.rawValue).data?.id
          break
        case 'text-delta':
          if (options.requiredAsk) break
          if (!streamed) onActivity({ kind: 'typing' })
          streamed = options.mobileChatReply?.(streamed, part.text) ?? streamed + part.text
          if ((!action || action.preview(streamed)) && (!receipts || receipts.preview(streamed, part.text)))
            onStreaming(streamed)
          break
        case 'text-end':
          flush()
          break
        case 'reasoning-start':
          onActivity({ kind: 'thinking' })
          break
        case 'tool-input-start':
          receipts?.call(part.toolName, part.id)
          onActivity({ kind: 'tool', tool: part.toolName })
          break
        case 'tool-call':
          receipts?.call(part.toolName, part.toolCallId)
          toolCallsUnderWay.add(part.toolCallId)
          onActivity({ kind: 'tool', tool: part.toolName })
          break
        case 'tool-result':
          receipts?.settled(part.toolCallId)
          recordTool(part.toolName, part.input, part.output)
          toolCallsUnderWay.delete(part.toolCallId)
          haltIfIdle()
          break
        case 'tool-error':
          receipts?.settled(part.toolCallId)
          recordTool(part.toolName, part.input, { error: String(part.error) })
          toolCallsUnderWay.delete(part.toolCallId)
          haltIfIdle()
          break
        case 'finish-step': {
          const usage = usageOf(part.usage)
          if (usage && hasBot()) {
            const { botId, runId } = options
            store.addUsage({ at: Date.now(), runId, transcriptId, botId, model: options.model.name(), ...usage })
          }
          break
        }
        case 'finish':
          finishReason = part.finishReason
          break
        case 'error':
          throw part.error
        case 'abort': // the SDK ends a timed-out stream as aborted, like one the caller aborted
          if (!options.abortSignal?.aborted && !halt.signal.aborted)
            throw new Error(strings().harness.modelSilent(options.silenceSeconds))
          break
        default: // the SDK streams many more part kinds; none of the others is shown or recorded
      }
    }
    flush()
    const broken = finishReason && brokenFinish()[finishReason]
    if (broken) throw new Error(broken)
    if (options.requiredAsk && !hasAsk && !halt.signal.aborted) throw new Error(options.requiredAsk.missing)
    const receipt = options.requiredAsk?.receipt?.()
    if (receipt && hasAsk && hasBot()) onEntry(store.append(transcriptId, { kind: 'bot', text: receipt }))
    const canReviewTask = finishReason === 'stop' && !halt.signal.aborted && receipts?.canReview()
    return { closing, finishReason, ...(canReviewTask && { canReviewTask }) }
  } catch (error) {
    failure = describeError(error).message
    throw error
  } finally {
    flush() // keep whatever was streamed before a failure
    const notice =
      !action?.localReply &&
      hasBot() &&
      ((finishReason === 'stop' && !failure && !halt.signal.aborted && action?.notice()) || receipts?.notice())
    if (notice) onEntry(store.append(transcriptId, { kind: 'bot', text: notice }))
    options.onTrace(endTrace(trace, Date.now(), failure))
  }
}

// the stream ended without a normal finish and usually without an error part: say why instead of going quiet
const brokenFinish = (): Partial<Record<FinishReason, string>> => ({
  interrupted: strings().harness.brokenFinish.interrupted,
  error: strings().harness.brokenFinish.error,
  'content-filter': strings().harness.brokenFinish.contentFilter,
  length: strings().harness.brokenFinish.length,
})

// The SDK reports the response id at the end of a step, after its paragraphs have been recorded.
const ResponseId = z.object({ id: z.string().min(1) })
const ResponseChunk = z.union([
  ResponseId.extend({ type: z.undefined().optional() }),
  z.object({ type: z.literal('response.created'), response: ResponseId }).transform((chunk) => chunk.response),
  z.object({ type: z.literal('message_start'), message: ResponseId }).transform((chunk) => chunk.message),
])
