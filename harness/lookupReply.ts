import type { Entry, TaskResult } from '../shared/bridge'
import { strings } from '../shared/strings'
import { isLegacyCommandReason, isUnverifiedTask, isUnverifiedResult } from '../shared/unverifiedResult'
import { claimsTaskSuccess, endsWithLookup } from './claimsTaskSuccess'
import type { Store } from './store'
import { recordedCommandFailure } from './taskEvidence'
import { chatConclusion } from './taskTranscript'

const MAX_RECENT_ENTRIES = 12
const MAX_REPORT_CHARS = 16_000
const MAX_ROWS = 8
const MAX_ROW_CHARS = 240

export function lookupReply(store: Store, botId: string, inputs: Entry[]) {
  if (inputs.some((input) => store.wasDeleted(botId, input.seq))) return
  const results = inputs.every((entry) => entry.kind === 'task-result')
    ? inputs.filter((entry) => entry.status === 'done' || isUnverifiedResult(entry))
    : [lookupSource(store, botId, inputs)]
  const replies = results.flatMap((result) => {
    if (!result) return []
    const last = chatConclusion(store, botId, result)
    return last ? [reportReply(store, result, last.text)] : []
  })
  return replies.join('\n\n') || strings().harness.chat.lookupIncomplete
}

function reportReply(store: Store, result: TaskResult, text: string) {
  const words = strings().harness.chat
  const rows = findings(text)
  if (result.status === 'done')
    return [strings().chat.messages.taskDone(plain(result.title)), ...excerpt(rows)].join('\n\n')
  const process = !result.unverifiedSeq && isLegacyCommandReason(result.text) && store.process(result.taskId)
  const failure = process && process.taskId === result.taskId && recordedCommandFailure(process)
  const reason = failure ? result.text + '\n' + strings().harness.tasks.commandFailure(failure) : result.text
  const receipt = words.lookupResult(plain(result.title), plain(reason), text.length)
  return rows.length ? [receipt, words.lookupExcerpt, ...excerpt(rows)].join('\n\n') : receipt
}

function excerpt(rows: string[]) {
  return rows.length ? ['```text\n' + rows.join('\n') + '\n```'] : []
}

function plain(text: string) {
  return text.replace(/[\\`*_{}[\]()<>!~|#]/gu, '\\$&')
}

function lookupSource(store: Store, botId: string, inputs: Entry[]): TaskResult | undefined {
  const [input] = inputs
  if (inputs.length !== 1) return
  if (input.kind !== 'user' || input.miniApp || input.appliedToTask || input.isMobileChat) return
  if (input.quote && store.wasDeleted(botId, input.quote.seq)) return
  const ids = input.text.match(/\bt[a-z0-9]{8,}\b/giu)
  if (ids) {
    if (ids.length !== 1 || input.quote) return
    const task = store.task(ids[0])
    if (!task || task.id !== ids[0] || task.requestedBy !== botId) return
    if (task.status !== 'done' && (task.status !== 'failed' || !isUnverifiedTask(task))) return
    return {
      kind: 'task-result',
      taskId: task.id,
      title: task.title,
      text: task.failureReason ?? '',
      status: task.status,
      unverifiedSeq: task.unverifiedSeq,
    }
  }
  if (!input.quote && !isFollowUp(input.text)) return
  const before = input.quote?.seq ?? input.seq - 1
  const recent = store.range(botId, Math.max(1, before - MAX_RECENT_ENTRIES + 1), before)
  const result = recent.findLast((entry) => entry.kind === 'task-result')
  if (!result || (result.status === 'failed' && !isUnverifiedResult(result))) return
  for (const entry of recent) {
    if (entry.seq <= result.seq || entry.kind === 'bot') continue
    if (entry.kind === 'user' && isFollowUp(entry.text)) continue
    if (entry.kind === 'tool' && (entry.name === 'read_history' || entry.name === 'search_history')) continue
    return
  }
  return result
}

export function isFollowUp(text: string) {
  return /(?:列出|查|看|读|核对).{0,12}任务\s*t[a-z0-9]{8,}\b|没做成|未核实|待核实|任务.{0,8}失败|为什么失败|(?:这|刚才|上个|之前).{0,8}(?:任务|进度|结果|过程)|^(?:你|请|快|倒是|给我|现在|就|把|说好|的|继续)*(?:列(?:出来|一下|清楚|出)?(?:呀|啊|吧|呢|给我|[。！？!?]|$)|读出来|展开|结果呢|查到了吗)|\b(?:why did (?:it|the task) fail|show (?:the|me the) (?:results|steps))\b/iu.test(
    text.trim(),
  )
}

function findings(text: string) {
  const rows = new Map<string, { heading: string; isPriority: boolean }>()
  let heading = ''
  let isCode = false
  const lines = text.slice(0, MAX_REPORT_CHARS).split(/\r?\n/u)
  if (text.length > MAX_REPORT_CHARS) lines.pop()
  for (const line of lines) {
    if (/^\s*(?:```|~~~)/u.test(line)) isCode = !isCode
    const row = line.trim()
    const isHeading = /^#{1,6}\s/u.test(row)
    if (isHeading && !isCode) heading = ''
    if (isCode || !row || row.length > MAX_ROW_CHARS || !/[\p{L}\p{N}]/u.test(row)) continue
    if (
      /```|~~~|https?:|:\/\/|sk-|bearer|token|cookie|password|secret|api[_ -]?key|密码|密钥|凭据|[a-z0-9_-]{24}|[<>]|^[$>]|run_command/iu.test(
        row,
      )
    )
      continue
    if (claimsTaskSuccess(row) || endsWithLookup(row)) continue
    if (isHeading) {
      heading = row
      continue
    }
    const isIssue = /未|缺|失败|待|无法|异常|\b(?:missing|pending|failed|unknown)\b/iu.test(row)
    if (!isIssue && !/\d/u.test(row)) continue
    if (!rows.has(row)) rows.set(row, { heading, isPriority: isIssue || /^\|.*\|/u.test(row) })
  }
  const selected = [...rows].sort(([, a], [, b]) => Number(b.isPriority) - Number(a.isPriority)).slice(0, MAX_ROWS)
  const keep = new Set(selected.map(([row]) => row))
  const excerpt: string[] = []
  let section = ''
  for (const [row, details] of rows) {
    if (!keep.has(row)) continue
    if (details.heading && section !== details.heading) excerpt.push(details.heading)
    section = details.heading
    excerpt.push(row)
  }
  return excerpt
}
