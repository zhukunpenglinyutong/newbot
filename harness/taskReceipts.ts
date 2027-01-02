import type { Entry } from '../shared/bridge'
import { askOf, TaskOffer } from '../shared/decisions'
import { strings } from '../shared/strings'
import { isUnverifiedResult, isUnverifiedTask } from '../shared/unverifiedResult'
import { taskCardOf } from '../shared/taskCard'
import { claimsExternalAction, endsWithLookup, mayClaimTask, queriedTaskId, taskStatements } from './claimsTaskSuccess'
import { isTaskRequest } from './isTaskRequest'
import { isFollowUp } from './lookupReply'
import type { Store } from './store'
import { isBareConfirmation } from './taskOffer'

export function taskReceipts(
  botId: string,
  store: Pick<Store, 'task' | 'taskDecision' | 'unfinishedTasks'>,
  inputs: Entry[] = [],
  lookup?: () => string | undefined,
) {
  const results = inputs.filter((entry) => entry.kind === 'task-result')
  const isReport = results.length > 0 && inputs.length === results.length
  const hasFailedResult = results.some((entry) => entry.status === 'failed')
  const verified = new Set<string>()
  if (hasFailedResult) {
    for (const result of results) {
      if (result.status !== 'done') continue
      for (const statement of taskStatements(result.text, true)) {
        if (statement.kind === 'success') verified.add(statement.text.trim())
      }
    }
  }
  const request = inputs.length === 1 && inputs[0].kind === 'user' ? inputs[0] : undefined
  const isTranslation =
    request &&
    /^(?:请|帮我|请帮我)?(?:翻译|译成|将.{0,80}翻译成|(?:please )?translate\b)[^。！？.!?]{0,50}[:：“「"]/iu.test(
      request.text.trim(),
    )
  const statusId =
    request && !isTranslation
      ? queriedTaskId(request.text, () =>
          store.unfinishedTasks().filter((task) => task.requestedBy === botId && task.source.kind === 'chat'),
        )
      : undefined
  const isStatus = statusId !== undefined
  const isConfirmation = Boolean(request && isBareConfirmation(request))
  const hasExternalRequest = Boolean(request && !isStatus && requestsExternalAction(request, isConfirmation))
  const isFollowUpRequest = request && !isTranslation && (request.quote || isFollowUp(request.text))
  const isNewRequest = request && !isFollowUpRequest && isTaskRequest(request.text)
  const hasUnverifiedReport = isReport && results.some(isUnverifiedResult)
  const created = new Map<string, string>()
  const duplicates = new Set<string>()
  const failures = new Set<string>()
  const started = new Set<string>()
  let proposal: { seq: number; offer: string } | undefined
  let hasClaim = false
  let hasFalseSuccess = false
  let hasLookup = false
  let pendingLookup = Boolean(lookup && (hasUnverifiedReport || isFollowUpRequest))
  let hasTool = false
  let hasExplanation = false
  let needsApproval = false
  let hasActiveTask = false
  let hasMissingReceipt = false
  let isWithheld = false
  const isCheckingSuccess = () =>
    hasFailedResult ||
    hasActiveTask ||
    Boolean(proposal) ||
    isStatus ||
    needsApproval ||
    created.size > 0 ||
    failures.size > 0 ||
    duplicates.size > 0

  function record(entry: Entry) {
    if (entry.kind !== 'tool') return
    const isHistory = entry.name === 'search_history' || entry.name === 'read_history'
    pendingLookup = Boolean(lookup && isHistory)
    hasTool = true
    if (entry.name === 'ask_user') {
      const ask = askOf(entry)
      if (ask?.kind === 'question' && ask.question.task) proposal = { seq: entry.seq, offer: ask.question.task.offer }
    }
    if (isHistory) hasLookup = false
    if (entry.name !== 'start_task') return
    if (
      entry.output &&
      typeof entry.output === 'object' &&
      'existingTaskId' in entry.output &&
      typeof entry.output.existingTaskId === 'string'
    ) {
      if (!created.has(entry.output.existingTaskId)) duplicates.add(entry.output.existingTaskId)
      return
    }
    if (
      entry.output &&
      typeof entry.output === 'object' &&
      'alreadyActive' in entry.output &&
      entry.output.alreadyActive === true
    ) {
      hasActiveTask = true
      return
    }
    const input = Action.safeParse(entry.input).data
    const action = input ? JSON.stringify(input) : ''
    const card = taskCardOf(entry)
    if (card?.name === 'start_task') {
      created.set(card.output.taskId, action)
      duplicates.delete(card.output.taskId)
      failures.delete(action)
      if (input) failures.delete(JSON.stringify({ ...input, botId: undefined }))
    } else if (
      typeof entry.output === 'object' &&
      entry.output &&
      'needsApproval' in entry.output &&
      entry.output.needsApproval === true
    ) {
      needsApproval = true
    } else if (typeof entry.output !== 'object' || !entry.output || !('error' in entry.output)) {
      hasMissingReceipt = true
    } else if (![...created.values()].includes(action)) {
      hasExplanation = false
      failures.add(action)
    }
  }

  function preview(text: string, delta: string) {
    if (isWithheld || hasFailedResult) return false
    isWithheld = Boolean(proposal) || mayClaimTask(text, delta, isCheckingSuccess() || hasExternalRequest)
    return !isWithheld && !(lookup && endsWithLookup(text))
  }

  function checked(text: string) {
    isWithheld = false
    if (!text.trim() || (isTranslation && !hasTool)) return text
    pendingLookup = Boolean(lookup && endsWithLookup(text))
    if (pendingLookup) {
      if (statusId || hasExternalRequest || proposal || created.size || isNewRequest) {
        pendingLookup = false
        hasLookup = true
      }
      return ''
    }
    const kept: string[] = []
    const isSettled = proposal && CONFIRMATION.test(text) && store.taskDecision(botId, proposal.seq)
    for (const statement of taskStatements(text, isCheckingSuccess())) {
      if (statement.kind === 'success' && hasFailedResult) {
        if (verified.has(statement.text.trim())) kept.push(statement.text)
        else hasFalseSuccess = true
      } else if (statement.kind === 'lookup') hasLookup = true
      else if (statement.kind !== 'ordinary' || (isSettled && CONFIRMATION.test(statement.text))) hasClaim = true
      else if (hasExternalRequest && claimsExternalAction(statement.text)) hasClaim = true
      else if (statusId && statement.text.includes(statusId) && STATUS.test(statement.text)) hasClaim = true
      else kept.push(statement.text)
    }
    const reply = kept.join('').trim()
    if (failures.size && FAILURE_EXPLANATION.test(reply)) hasExplanation = true
    return reply
  }

  function notice() {
    const words = strings().harness.chat
    if (started.size || hasMissingReceipt || duplicates.size) return words.taskReceiptUnknown
    if (hasActiveTask && !failures.size) return words.taskAlreadyActive
    if (hasFalseSuccess) return words.taskResultUnknown
    if (needsApproval && !proposal && !created.size) return words.taskNeedsApproval
    if (pendingLookup && !hasClaim && !failures.size && !proposal && !created.size) return lookup?.()
    if (!hasClaim && !hasLookup && (isReport || hasExplanation || !failures.size)) return
    if (proposal && !created.size) {
      const decision = store.taskDecision(botId, proposal.seq)?.taskDecision
      if (!decision) return words.taskPendingApproval
      if (decision.offer !== proposal.offer) return words.taskReceiptUnknown
      if (decision.isDuplicate) return words.taskAlreadyAttempted
      if (!decision.isAccepted) return words.taskNotStarted
      if (!decision.taskId) return words.taskReceiptUnknown
      return receipts([decision.taskId])
    }
    if (failures.size) return created.size ? words.taskReceiptMismatch : words.taskStartFailed
    if (!created.size && isStatus) {
      if (!statusId) return words.taskStatusUnknown
      const current = store.task(statusId)
      if (current?.requestedBy !== botId || current.id !== statusId) return words.taskStatusUnknown
      if (isUnverifiedTask(current))
        return lookup ? lookup() : words.taskStatus(statusId, strings().task.phase.unverified)
      const phase = current.status === 'running' && current.isStopRequested ? 'stopping' : current.status
      return words.taskStatus(statusId, strings().task.phase[phase])
    }
    if (!created.size) return words.taskNotStarted
    return receipts([...created.keys()])
  }

  function receipts(ids: string[]) {
    const words = strings().harness.chat
    const lines: string[] = []
    for (const id of ids) {
      const current = store.task(id)
      if (current?.requestedBy !== botId || current.source.kind !== 'chat') return words.taskReceiptUnknown
      if (current.status === 'waiting' && ids.length === 1) return words.taskWaiting
      const receipt = current.status === 'waiting' ? words.taskQueued : words.taskCreated
      lines.push(receipt(current.title, current.id))
    }
    return lines.join('\n')
  }

  return {
    record,
    preview,
    checked,
    notice,
    call(name: string, id: string) {
      hasTool = true
      if (name === 'start_task') started.add(id)
    },
    settled: (id: string) => started.delete(id),
    canReview: () => (hasClaim || hasLookup) && !hasTool && !isReport && !isStatus && !isConfirmation,
  }
}

const Action = TaskOffer.pick({ title: true, brief: true, botId: true, flowId: true, evidence: true }).partial({
  botId: true,
})
const CONFIRMATION = /请.{0,16}(?:确认|同意)|等你.{0,12}(?:确认|同意)|\bplease (?:confirm|approve)\b/iu
const STATUS =
  /进行中|排队|等待|还在跑|已停|中断|失败|已结束|未启动|不存在|\b(?:running|queued|stopped|interrupted|failed|done)\b/iu
const FAILURE_EXPLANATION =
  /已取消|已撤销|已放弃|(?:创建|启动|派发|安排|发起)失败|(?:未能|没能|没有|无法)(?:创建|启动|开|派发|安排|发起)|\b(?:cancell?ed|failed to start|could not start|couldn't create)\b/iu

function requestsExternalAction(request: Extract<Entry, { kind: 'user' }>, isConfirmation: boolean) {
  if (request.miniApp || request.appliedToTask || request.isMobileChat) return false
  if (isConfirmation)
    return !/^(?:(?:需要|要|让)?我(?:来|帮你)?|请)?(?:总结|回顾|复述|解释|汇总)|\b(?:summarize|recap|explain)\b/iu.test(
      request.quote?.text.trim() ?? '',
    )
  const command = request.text.trim().replace(/^(?:(?:请你?|麻烦你?|帮我|给我|现在|立刻|马上|please\b)\s*)+/iu, '')
  if (/[?？]|不要|不用|只分析|先别|假如|如果|\b(?:if|do not|don't)\b/iu.test(command)) return false
  return /^(?:(?:合并|merge)\s*(?:PR\b|#\d+|pull request)|触发|发布|发版|部署|推送|执行命令|运行命令|写入|保存到|上传|(?:trigger|publish|deploy|push|save|upload|run (?:the )?command)\b)/iu.test(
    command,
  )
}
