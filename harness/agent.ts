import { createMobileSession, type DesktopTurn } from './mobileSession'
import fs from 'node:fs'
import type { ModelMessage } from 'ai'
import type { AttachmentFile } from '../shared/attachment'
import type { Entry, HarnessEvent, Quote } from '../shared/bridge'
import { type ContextView, joinSections } from '../shared/debug'
import { MAIN_BOT_ID } from '../shared/bot'
import { askOf, type Decision, questionForAnswer, quotedText } from '../shared/decisions'
import type { Limits } from '../shared/limits'
import { strings } from '../shared/strings'
import { latestVersion } from '../shared/miniApp'
import { newId } from '../shared/newId'
import { withTaskCard } from '../shared/taskCard'
import { saveAttachments } from './attachments'
import { createBotSettings } from './botSettings'
import { createChatTranscript, quotePreview } from './chatTranscript'
import { chatTurnTools } from './chatTurnTools'
import { collaborationNote, createCollaborations } from './collaborations'
import { createCompaction } from './compaction'
import { describeContext, GUESSED_TOKENS_PER_CHAR, withMeasure } from './context'
import { describeError, NoKeyError } from './describeError'
import { answerDutyOffer, setReview } from './duty'
import type { CliTools } from './cliTools'
import type { CodingAgents } from './codingAgents'
import type { Mcp } from './mcp'
import { miniAppFolder, miniAppOf } from './miniApps'
import { systemSections, turnNote } from './prompt'
import { reviewTask } from './reviewTask'
import { createQuestionReviewer } from './reviewQuestions'
import { type ModelChoices, type ModelObject, modelIdOf, runModel } from './runModel'
import type { Skills } from './skills'
import type { Store } from './store'
import { prepareTaskControl, type TaskControl } from './taskControl'
import { createTaskOffers } from './taskOffer'
import { createTaskRunner } from './tasks'
import { chatConclusion } from './taskTranscript'
import { taskView } from './taskViews'
import { withRoutineReport } from './routineReports'
import { streamingThrottle } from './streamingThrottle'
import { runTurn } from './turn'
import type { BotBrain, EntryInput } from './types'
import type { SearchConfig } from './webSearch'
import type { Workspace } from './workspace'

interface HarnessOptions {
  store: Store
  workspace: Workspace
  recipient?: () => string | undefined
  canRepeat?: (grant: string, botId: string) => boolean
  getModel: () => ModelObject | null // the main model; null = none chosen yet
  models: ModelChoices
  searchConfig: () => SearchConfig | null
  windowTokensOf: (model: string) => number
  mcp: Mcp
  codingAgents: CodingAgents
  cliTools: CliTools
  skills: Skills
  emit: (e: HarnessEvent) => void
  limits: () => Limits // read at the start of every turn and task: a change applies from the next one
  isOkrOn: () => boolean // OKR mode, read like limits
}

/** Inputs waiting for a bot's running turn to end (user messages, task results); the next turn reads them all at once. */
interface Batch {
  control?: TaskControl
  runId: string
  inputs: EntryInput[]
  turn: Promise<void>
  isShown: boolean // its user messages are on screen as queued; false when the turn starts right away
}

// a message of attachments only still shows up as a queued bubble
const queuedTexts = (inputs: EntryInput[]) =>
  inputs.flatMap((input) => (input.kind === 'user' ? [input.text || strings().harness.chat.attachment] : []))

export function createHarness(options: HarnessOptions) {
  const { store, workspace, getModel, limits } = options
  const { read: readTranscript, clear: clearTranscripts, withoutDeletedQuote } = createChatTranscript(store)
  let isDebug = false // context and trace events cost a copy of the prompt and of every step: sent only while someone looks
  const emit = (event: HarnessEvent) => {
    if (isDebug || (event.kind !== 'context' && event.kind !== 'trace')) options.emit(event)
    if (event.kind === 'entry' && settlesOrAsks(event.entry))
      options.emit({ kind: 'decisions', botId: event.botId, count: store.decisionCount(event.botId) })
  }
  const queues = new Map<string, Promise<unknown>>()
  const inFlight = new Map<string, number>() // waiting + running turns per bot
  const batches = new Map<string, Batch>() // per bot: the waiting turn that later messages join
  const replies = new Map<
    string,
    { runId: string; stop: AbortController; main: ModelObject; brain: BotBrain; text: string }
  >()
  const track = (id: string, d: number) => inFlight.set(id, (inFlight.get(id) ?? 0) + d)
  const tasks = createTaskRunner({ ...options, emit, deliver })
  const offers = createTaskOffers(store, tasks, emit, (id) =>
    Boolean(replies.get(id)?.stop.signal.aborted || batches.get(id)?.inputs.some((entry) => entry.kind === 'user')),
  )
  const collaborations = createCollaborations(store, emit, tasks.checkFollowUps)
  const questionReviews = createQuestionReviewer(store, emit)
  const { switchModel, ...settings } = createBotSettings({ ...options, emit, onChange: refreshContext })
  for (const { botId, runId, inputs } of store.queuedBatches()) {
    const recovered = inputs.map((input) =>
      input.appliedToTask ? input : { ...withoutDeletedQuote(botId, input), kind: 'unsent' as const },
    )
    store.appendTurn(botId, runId, recovered)
  }
  const tokensPerChar = new Map<string, number>() // per bot, from the API's count of its last turn
  const { compact, recentWindow, lineOf } = createCompaction(store, limits)

  function refreshContext(botId: string) {
    if (isDebug && !replies.has(botId) && store.get().bots[botId])
      emit({ kind: 'context', botId, context: chatInput(botId, null).context })
  }

  /** Use the latest summary, but keep the model and prompt this turn started with, even if compaction took a while. */
  function chatInput(
    botId: string,
    images: Workspace | null,
    control?: TaskControl,
    inputs: Entry[] = [],
    taskContext = '',
  ) {
    const state = store.get()
    const reply = replies.get(botId)
    const { model: chatModel, customPrompt } = reply?.brain ?? state.bots[botId]
    const bot = { ...state.bots[botId], model: chatModel, customPrompt }
    const pending = store.decisions(botId)
    const open = inputs.length ? offers.expire(botId, pending) : pending
    const { messages: prior, transcript } = readTranscript(botId, images, isDebug)
    const current = limits()
    const active = store.unfinishedTasks()
    const own = active.filter((task) => task.requestedBy === botId)
    const tasksOfBot = store.tasksRequestedBy(botId, own.length + current.endedTasksShown)
    const delegated = active.filter(
      (task) => task.requestedBy !== botId && (task.botId === botId || botId === MAIN_BOT_ID),
    )
    const main = modelName(reply?.main ?? getModel())
    const model = bot.model?.model ?? main
    const mcpConfigured = options.mcp.configured()
    const sections = systemSections(
      state,
      store.sidebar(),
      bot,
      mcpConfigured,
      options.codingAgents.installed(),
      {
        main,
        chat: bot.model,
        tasks: bot.taskModel,
        accounts: options.models.accounts(),
      },
      options.isOkrOn(),
    )
    const isCurrent = () =>
      reply === replies.get(botId) &&
      !reply?.stop.signal.aborted &&
      !batches.get(botId)?.inputs.some((input) => input.kind === 'user' && !input.miniApp?.isSentByApp)
    const { tools, requiredAsk } = chatTurnTools({
      botId,
      store,
      emit,
      tasks,
      limits: current,
      models: options.models,
      control,
      isCurrent,
      delegated,
      inputs,
      pending,
      main: reply?.main,
      signal: reply?.stop.signal,
      isOkrOn: options.isOkrOn(),
      skills: options.skills,
      mcpConfigured,
      switchModel,
    })
    const sources = inputs.filter((entry) => entry.kind === 'user')
    const note = [
      taskContext,
      turnNote(tasksOfBot, current.endedTasksShown, new Date(), delegated, open),
      collaborationNote(store, botId),
      requiredAsk && 'accepts' in requiredAsk && requiredAsk.reminder,
      sources.length > 1 && '本轮用户消息的序号（按顺序）：' + sources.map((entry) => entry.seq).join('、'),
    ]
      .filter(Boolean)
      .join('\n')
    const messages: ModelMessage[] = [...prior, { role: 'user', content: note }]
    const windowTokens = options.windowTokensOf(model)
    const parts = { model, windowTokens, sections, transcript, messages, tools }
    const context = describeContext(
      { ...parts, ...recentWindow() },
      tokensPerChar.get(botId) ?? GUESSED_TOKENS_PER_CHAR,
    )
    return { system: joinSections(sections), messages, tools, context, requiredAsk, pending, isCurrent }
  }

  /** One turn: record the inputs, let the model work with tools, and stream every paragraph it writes as its own message. */
  function run(botId: string, { inputs, isShown, runId, control }: Batch) {
    const main = getModel()
    if (!store.get().bots[botId]) throw new Error(strings().harness.unknownBot(botId))
    const record = inputs.flatMap((input): EntryInput[] => {
      const entry = withoutDeletedQuote(botId, input)
      if (main || entry.kind === 'task-result' || (entry.kind === 'user' && entry.appliedToTask)) return [entry]
      return isShown && entry.kind === 'user' ? [{ ...entry, kind: 'unsent' }] : []
    })
    const read = store.appendTurn(botId, runId, record)
    if (isShown && queuedTexts(inputs).length) emit({ kind: 'queued', botId, texts: [] })
    for (const entry of read) emit({ kind: 'entry', botId, entry })
    if (!main) throw new NoKeyError()
    return reply({ botId, runId, main, read, control })
  }

  async function reply({ botId, runId, main, read, control, phone }: DesktopTurn) {
    const brain = store.get().bots[botId]
    emit({ kind: 'busy', botId, busy: true, runId })
    const stop = new AbortController()
    const active = { runId, stop, main, brain, text: '' }
    replies.set(botId, active)
    try {
      const model = runModel(main, brain.model, options.models)
      const compaction = await compact(botId, main, runId, stop.signal)
      stop.signal.throwIfAborted()
      const turn = chatInput(botId, workspace, control, read, phone?.taskContext)
      const { system, messages, tools, context, requiredAsk, pending, isCurrent } = turn
      let counted: ContextView = context
      emit({ kind: 'context', botId, context })
      const maxSteps = limits().chatSteps
      const { finishReason, canReviewTask } = await runTurn({
        store,
        botId,
        transcriptId: botId,
        runId,
        model,
        system,
        messages,
        tools,
        requiredAsk,
        inputs: read,
        isCurrent: !phone && !control ? isCurrent : undefined,
        maxSteps,
        silenceSeconds: limits().modelSilenceSeconds,
        stopSignal: stop.signal,
        onStreaming: streamingThrottle((text) => {
          if (phone) active.text = text
          emit({ kind: 'streaming', botId, text })
        }),
        onEntry: (entry) => {
          if (entry.kind === 'tool' && ['request_flow_change', 'request_follow_up'].includes(entry.name)) return
          const result = read.length === 1 ? read[0] : undefined
          const visible = withTaskCard(withRoutineReport(botId, result, entry, store.task))
          if (!visible) return
          phone?.onEntry(visible)
          emit({ kind: 'entry', botId, entry: visible })
        },
        onActivity: (activity) => emit({ kind: 'activity', botId, activity }),
        trace: {
          title: strings().harness.chat.traceTitle,
          inputs: read.map((entry) => lineOf(entry, brain.name)),
          compaction,
        },
        onTrace: (trace) => {
          emit({ kind: 'trace', botId, trace })
          const usage = trace.steps[0]?.usage
          if (!usage || counted.measured) return
          counted = withMeasure(counted, usage)
          tokensPerChar.set(botId, counted.tokensPerChar)
          emit({ kind: 'context', botId, context: counted })
        },
      })
      if (finishReason === 'tool-calls') throw new Error(strings().harness.chat.outOfSteps(maxSteps))
      if (canReviewTask && !control && !phone && !pending.length && maxSteps > 1)
        await reviewTask({ store, emit, botId, runId, model: model.current, read, isCurrent, signal: stop.signal })
      if (pending.length && !requiredAsk && isCurrent())
        questionReviews.start({ botId, runId, model: model.current, inputs: read, pending })
    } catch (error) {
      if (!stop.signal.aborted) throw error
    } finally {
      replies.delete(botId)
      if (stop.signal.aborted) offers.expire(botId, store.decisions(botId), read)
      emit({ kind: 'busy', botId, busy: false, runId })
      refreshContext(botId)
    }
    return { isStopped: stop.signal.aborted }
  }

  /** Turns of the same bot run one after another; different bots run in parallel. Inputs are read when the turn starts. */
  function enqueue(botId: string): Promise<void> {
    track(botId, 1)
    const turn = (queues.get(botId) ?? Promise.resolve())
      .catch(() => undefined) // a failed turn has already reported its error; the next one runs regardless
      .then(() => {
        const batch = batches.get(botId)
        batches.delete(botId)
        if (batch) return run(botId, batch)
      })
      .then(
        () => undefined,
        (error: unknown) => emit({ kind: 'error', botId, ...describeError(error) }),
      )
      .finally(() => track(botId, -1))
    queues.set(botId, turn)
    return turn
  }

  function deliver(botId: string, incoming?: EntryInput): Promise<void> {
    questionReviews.cancel(botId)
    const waiting = batches.get(botId)
    const { input, control, taskNotice, apply } = prepareTaskControl(botId, incoming, waiting, store, tasks)
    apply?.()
    const runId = waiting?.runId ?? newId('run')
    const isShown = waiting?.isShown ?? Boolean(inFlight.get(botId))
    const isQueued = isShown && input?.kind === 'user'
    if (isQueued) store.queue(botId, runId, input)
    const turn = waiting?.turn ?? enqueue(botId)
    const previous = waiting?.inputs ?? []
    const inputs = input ? [...previous, input] : previous
    batches.set(botId, { runId, inputs, turn, isShown, control })
    if (isQueued) emit({ kind: 'queued', botId, texts: queuedTexts(inputs), taskNotice })
    return turn
  }

  function quoteOf(botId: string, seq: number, pending: Decision[]): Quote {
    const [entry] = store.range(botId, seq, seq)
    const text = entry && quotedText(entry, pending)
    if (text === undefined) throw new Error(strings().harness.chat.quoteMissing)
    return quotePreview(seq, text)
  }

  function miniAppRef(botId: string, id: string, isSentByApp: boolean) {
    const app = miniAppOf(store, botId, id)
    return { id, name: app.name, version: latestVersion(app).version, isSentByApp }
  }

  const mobile = createMobileSession({
    workspace,
    isOkrOn: options.isOkrOn,
    searchConfig: options.searchConfig,
    recipient: options.recipient,
    store,
    emit,
    getModel,
    models: options.models,
    cancelReview: questionReviews.cancel,
    desktopReply: reply,
    limits,
    tasks,
    busy: (id) => Boolean(inFlight.get(id)),
    running: (id) => replies.get(id),
    schedule: (id, turn) => {
      track(id, 1)
      const done = turn.finally(() => track(id, -1))
      queues.set(id, done)
    },
  })
  return {
    mobile,
    send(
      botId: string,
      text: string,
      files: AttachmentFile[] = [],
      quoteSeq: number | null = null,
      miniAppId: string | null = null,
    ) {
      const pending = store.decisions(botId)
      const target = quoteSeq ?? (files.length ? null : questionForAnswer(pending, text))
      const quote = target === null ? undefined : quoteOf(botId, target, pending)
      const miniApp = miniAppId === null ? undefined : miniAppRef(botId, miniAppId, false)
      const attachments = saveAttachments(workspace, files)
      return deliver(botId, {
        kind: 'user',
        text,
        ...(attachments.length ? { attachments } : {}),
        ...(quote ? { quote } : {}),
        ...(miniApp ? { miniApp } : {}),
      })
    },
    /** newbot.ask: the page sends its bot a message in the user's name, marked as coming from it. */
    askFromMiniApp(botId: string, miniAppId: string, text: string) {
      return deliver(botId, { kind: 'user', text, miniApp: miniAppRef(botId, miniAppId, true) })
    },
    startRoutine: tasks.startRoutine,
    answerTaskOffer: offers.answer,
    checkFollowUps: tasks.checkFollowUps,
    answerCollaboration: collaborations.answerCollaboration,
    /** For debug mode: null for a bot the harness does not know (yet). */
    context: (botId: string): ContextView | null => (store.get().bots[botId] ? chatInput(botId, null).context : null),
    setDebug(isOn: boolean) {
      isDebug = isOn
      if (!isOn) clearTranscripts()
    },
    /** Deletes a bot let go, with everything the harness keeps of it. */
    deleteBot(botId: string) {
      const bot = store.get().bots[botId]
      if (!bot) throw new Error(strings().harness.unknownBot(botId))
      if (store.get().roster.includes(botId)) throw new Error(strings().harness.botNotDismissed)
      const folders = bot.miniApps.map((app) => workspace.resolve(miniAppFolder(app.id)))
      const partners = collaborations.partners(botId)
      store.deleteBot(botId, () => {
        for (const folder of folders) fs.rmSync(folder, { recursive: true, force: true })
        options.skills.removeBot(botId)
      })
      clearTranscripts()
      for (const id of partners) emit({ kind: 'collaborations', botId: id })
      mobile.running(botId)?.stop.abort()
      questionReviews.cancel(botId)
      batches.delete(botId)
      tasks.stopDeleted()
      tokensPerChar.delete(botId)
    },
    startWaitingTasks: tasks.startWaiting,
    stopAllTasks: tasks.stopAll,
    ...settings,
    answerSkillOffer(botId: string, offer: string, names: string[]) {
      const card = store.chatOffer(botId, offer)
      if (card?.ask.kind !== 'skill' || card.status === 'expired') throw new Error(strings().harness.skills.offerGone)
      if (card.status !== 'pending') throw new Error(strings().harness.askNotWaiting)
      const answered = options.skills.answer(botId, offer, names)
      const entry = store.append(botId, { kind: 'skill-answer', offer, ...answered })
      emit({ kind: 'entry', botId, entry })
      void deliver(botId)
    },
    /** The user answered a duty card in this bot's chat: recorded at once, like an install card's answer, then the bot reads it. */
    answerDutyOffer(botId: string, offer: string, isAccepted: boolean, isReviewOn: boolean) {
      const entry = store.append(
        botId,
        answerDutyOffer(store, emit, botId, offer, isAccepted, options.isOkrOn() ? isReviewOn : undefined),
      )
      emit({ kind: 'entry', botId, entry })
      if (entry.kind === 'duty-answer' && entry.isAccepted) {
        const other = botId === MAIN_BOT_ID ? entry.botId : MAIN_BOT_ID
        if (other !== botId) emit({ kind: 'decisions', botId: other, count: store.decisionCount(other) })
      }
      void deliver(botId)
    },
    setDutyReview: (botId: string, isOn: boolean) => setReview(store, emit, botId, isOn),
    deleteMessages(botId: string, seqs: number[]) {
      if (!store.get().roster.includes(botId)) throw new Error(strings().harness.unknownBot(botId))
      store.deleteMessages(botId, seqs)
      offers.expire(botId, store.decisions(botId))
      collaborations.invalidate(botId, seqs)
      questionReviews.cancel(botId)
      emit({ kind: 'deleted', botId, seqs, count: store.decisionCount(botId), preview: store.preview(botId) })
    },
    ignoreAsk(botId: string, seq: number, isIgnored: boolean) {
      const [entry] = store.range(botId, seq, seq)
      const ask = entry && askOf(entry)
      if (ask?.kind === 'question' && ask.question.task) throw new Error(strings().harness.askNotWaiting)
      questionReviews.cancel(botId)
      if (!isIgnored) {
        store.unignoreAsk(botId, seq)
        options.emit({ kind: 'unignored', botId, seq })
        options.emit({ kind: 'decisions', botId, count: store.decisionCount(botId) })
        return
      }
      if (!store.decisions(botId).some((decision) => decision.seq === seq))
        throw new Error(strings().harness.askNotWaiting)
      emit({ kind: 'entry', botId, entry: store.append(botId, { kind: 'ask-ignored', ask: seq }) })
    },
    /**
     * Stops the turn the user saw running, keeping what it wrote so far; a stop that comes after that turn ended leaves
     * the next one alone. Messages queued behind it still get their turn.
     */
    stopReply(botId: string, runId: string) {
      const running = mobile.running(botId)
      if (running?.runId === runId) running.stop.abort()
    },
    amendTask: tasks.amend,
    stopTask(botId: string, taskId: string) {
      if (store.task(taskId)?.botId !== botId) throw new Error(strings().harness.noRunningTask(taskId))
      tasks.stop(taskId)
    },
    taskConclusion(botId: string, resultSeq: number) {
      if (!store.get().roster.includes(botId)) throw new Error(strings().harness.unknownBot(botId))
      const [result] = store.range(botId, resultSeq, resultSeq)
      const conclusion = result?.kind === 'task-result' ? chatConclusion(store, botId, result)?.text : undefined
      if (conclusion === undefined) throw new Error(strings().harness.tasks.conclusionMissing)
      return conclusion
    },
    taskProcess(botId: string, taskId: string) {
      const task = store.task(taskId)
      if (task?.botId !== botId) throw new Error(strings().harness.unknownTask(taskId))
      return { task: taskView(task), process: tasks.process(taskId) }
    },
  }
}

const modelName = (model: ModelObject | null) => (model === null ? strings().harness.chat.noModel : modelIdOf(model))

/** An entry that can change which asks of a chat wait on the user: an ask, an answer to a card, an ignore, a user message. */
function settlesOrAsks(entry: Entry): boolean {
  return (
    entry.kind === 'user' ||
    entry.kind === 'duty-answer' ||
    entry.kind === 'skill-answer' ||
    entry.kind === 'ask-ignored' ||
    askOf(entry) !== undefined
  )
}
