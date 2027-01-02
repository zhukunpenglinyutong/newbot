import { experimental_createSteering, type StepResult, type ToolSet } from 'ai'
import { z } from 'zod'
import type { Entry } from '../shared/bridge'
import { FlowSaved } from '../shared/flow'
import { strings } from '../shared/strings'
import { actionRequest } from './actionRequest'
import type { Store } from './store'

interface Options {
  store: Store
  botId: string
  inputs?: Entry[]
  tools: ToolSet
  isCurrent?: () => boolean
  maxSteps: number
}

export function chatAction({ store, botId, inputs, tools, isCurrent, maxSteps }: Options) {
  const request = inputs?.length === 1 ? inputs[0] : undefined
  if (!isCurrent || request?.kind !== 'user' || request.isMobileChat || request.miniApp || request.appliedToTask) return
  if (/^(?:请|帮我|请帮我)?(?:翻译|译成|复述|原样输出|举例|(?:please )?translate\b)/iu.test(request.text.trim())) return
  const action = actionRequest(store, botId, request)
  const words = strings().harness.chat
  const current = () =>
    isCurrent() &&
    !store.wasDeleted(botId, request.seq) &&
    (!request.quote || !store.wasDeleted(botId, request.quote.seq))
  const targets = new Map(action?.kind === 'delete_flow' ? action.targets.map((flow) => [flow.id, flow.name]) : [])
  const isDeletionChoice = action?.kind === 'delete_flow' && Boolean(request.quote)
  const canContinue = action && action.kind !== 'status' && tools[action.kind] && maxSteps >= 3
  const steering = canContinue ? experimental_createSteering() : undefined
  const attempted = new Set<string>()
  const deleted = new Set<string>()
  let saved: string | undefined
  let reason: string | undefined
  let hasTool = false
  let hasQuestion = false
  let isPending = false
  let isContinuing = false

  function guard(name: string, tool: ToolSet[string]): ToolSet[string] {
    const execute = tool.execute
    if (!execute) return tool
    return {
      ...tool,
      execute(input, options) {
        if (!isContinuing && !(isDeletionChoice && name === 'delete_flow')) return execute(input, options)
        if (!current()) throw new Error(strings().harness.tasks.changed)
        const fields = Scope.parse(input)
        const id = name === 'delete_flow' ? fields.id : name
        if (
          !id ||
          attempted.has(id) ||
          (name === 'delete_flow' && !targets.has(id)) ||
          (name === 'save_flow' && fields.id) ||
          (name === 'ask_user' && (fields.task || fields.replaces?.length))
        )
          throw new Error(words.outOfScope)
        attempted.add(id)
        return execute(input, options)
      },
    }
  }

  function activeTools() {
    if (!action || !isContinuing) return
    if (!current() || hasQuestion || saved || (targets.size && deleted.size === targets.size)) return []
    return action.kind === 'delete_flow' && !targets.size ? ['ask_user'] : [action.kind, 'ask_user']
  }

  function record(entry: Entry) {
    if (entry.kind !== 'tool') return
    hasTool = true
    isPending = entry.name === action?.kind
    if (!action) return
    const result = Receipt.safeParse(entry.output).data
    if (!result) return
    if (entry.name === 'ask_user' && result.question) hasQuestion = true
    if (entry.name !== action?.kind) return
    if (result.error?.startsWith('Error: ')) reason = result.error.slice(7, 307)
    if (entry.name === 'delete_flow' && result.deleted) deleted.add(result.deleted)
    if (entry.name === 'save_flow') saved = FlowSaved.safeParse(entry.output).data?.mention
    if (entry.name === 'create_routine' && result.id)
      saved = store.get().bots[botId]?.routines.find((item) => item.id === result.id)?.name
  }

  function withhold(text: string) {
    if (action && !hasQuestion) {
      if (isContinuing || (action.kind === 'delete_flow' && deleted.size > 0 && deleted.size < targets.size))
        return true
      if (!deleted.size && !saved && !explainsBlock(text)) return true
    }
    return stalled(text)
  }

  function failure(message: string) {
    return reason ? message + '\n\n' + plain(reason) : message
  }

  function notice() {
    if ((!isPending && !isContinuing) || hasQuestion || !current()) return
    if (action?.kind === 'delete_flow') {
      if (!deleted.size) return failure(words.noFlowDeleted)
      const names = [...deleted].map((id) => plain(targets.get(id) ?? id)).join('、')
      const remaining = Math.max(0, targets.size - deleted.size)
      const result = words.deletedFlows(deleted.size, names, remaining)
      return remaining ? failure(result) : result
    }
    if (action?.kind === 'save_flow') return saved ? words.savedFlow(saved) : failure(words.noFlowSaved)
    if (action?.kind === 'create_routine') return saved ? words.createdRoutine(saved) : failure(words.noRoutineCreated)
    return hasTool ? words.actionIncomplete : words.actionNotStarted
  }

  return {
    localReply: action?.kind === 'status' && current() ? words.previousDeletion(action.deleted) : undefined,
    isSettled: () =>
      isContinuing &&
      (attempted.has('ask_user') ||
        attempted.has('save_flow') ||
        attempted.has('create_routine') ||
        (targets.size > 0 && [...targets.keys()].every((id) => attempted.has(id)))),
    steering,
    tools:
      steering || isDeletionChoice
        ? Object.fromEntries(Object.entries(tools).map(([name, tool]) => [name, guard(name, tool)]))
        : tools,
    prepareStep: () => ({ activeTools: activeTools() }),
    onStepEnd({ stepNumber, finishReason, toolCalls, text }: StepResult<ToolSet>) {
      if (!stepNumber && !toolCalls.length && action && !text.trim()) isPending = true
      if (!steering || stepNumber !== 0 || finishReason !== 'stop' || toolCalls.length || !current() || !withhold(text))
        return
      isContinuing = true
      void steering.queue(
        '平台核对提醒（没有新增用户授权）：上一条只有文字，尚未调用工具。只处理用户原话明确要求的操作，调用对应工具并核对返回结果。不可猜测对象、扩大范围或重复执行。条件不够请用 ask_user 澄清，不能只承诺稍后做。',
      )
    },
    preview: (text: string) => !action && !stalled(text),
    checked(text: string) {
      if (!text.trim()) return text
      isPending = withhold(text)
      if (!isPending) return text
      const paragraph = text.trimEnd().lastIndexOf('\n\n')
      return !action && paragraph > 0 ? text.slice(0, paragraph) : ''
    },
    record,
    notice,
  }
}

const Scope = z.object({
  id: z.string().optional(),
  task: z.unknown().optional(),
  replaces: z.array(z.number()).optional(),
})
const Receipt = z.object({
  deleted: z.string().optional(),
  error: z.string().optional(),
  id: z.string().optional(),
  question: z.string().optional(),
})

function plain(text: string) {
  return text.replace(/[\\`*_{}[\]()<>!~|#]/gu, '\\$&')
}

function explainsBlock(text: string) {
  return /[？?]|不能|无法|没法|没有|未能|不足|缺少|需要|请补充|请确认|不确定|失败|上限|超出|\b(?:cannot|unable|need|missing|failed|please confirm)\b/iu.test(
    text,
  )
}

function stalled(text: string) {
  const tail = text
    .slice(-200)
    .trim()
    .replace(/[*_]/gu, '')
    .replace(/[。！!.]+$/u, '')
    .split(/[。！!?？\n]/u)
    .at(-1)
    ?.trim()
  if (
    !tail ||
    /没有|不会|不再|不能|还没|无法|没法|未能|尚未|不要|等你|如果|假如|确认后|示例|例如|\b(?:if|example|once)\b/iu.test(
      tail,
    )
  )
    return false
  if (
    /^(?:好[的，,]|我|现在|马上|这就|抱歉|继续).{0,70}(?:删掉|接着做|继续(?:处理|执行)?|一步步做完|马上处理|这就去做)[:：]?$/u.test(
      tail,
    )
  )
    return true
  if (
    /^(?:I['’]ll|I will|let me) (?:now )?(?:continue|delete|save|create|update|finish)(?: it| this| them| now| for you)*[:：]?$/iu.test(
      tail,
    )
  )
    return true
  return /^(?:现在|马上|这就|立即|接着|我先|我来|继续|一步步|我把|我再|好[的，,]).{0,80}(?:做|处理|继续|执行|操作|删|保存|存成|修改|创建|安排|写入|提交|更新)[^:：]*[:：]$/u.test(
    tail,
  )
}
