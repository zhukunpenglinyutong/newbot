import { z } from 'zod'
import type { Entry } from '../shared/bridge'
import { askOf } from '../shared/decisions'
import type { Flow } from '../shared/flow'
import type { Store } from './store'

type Request = Extract<Entry, { kind: 'user' }>
type Action =
  | { kind: 'delete_flow'; targets: Flow[] }
  | { kind: 'save_flow' | 'create_routine' }
  | { kind: 'status'; deleted: number }

export function actionRequest(store: Store, botId: string, request: Request): Action | undefined {
  if (!isStatus(request.text)) return requestedChange(store, botId, request)
  const recent = store.range(botId, Math.max(1, request.seq - STATUS_LOOKBACK_ENTRIES), request.seq - 1)
  const deleted = new Set<string>()
  let before = request.seq
  for (const entry of recent.reverse()) {
    if (entry.seq !== before - 1) return
    before = entry.seq
    if (entry.kind === 'tool' && entry.name === 'delete_flow') {
      const receipt = Deletion.safeParse(entry.output).data
      if (receipt) deleted.add(receipt.deleted)
      continue
    }
    if (entry.kind === 'bot' || (entry.kind === 'user' && isStatus(entry.text))) continue
    if (entry.kind !== 'user' || !entry.quote || entry.miniApp || entry.isMobileChat || entry.appliedToTask) return
    if (requestedChange(store, botId, entry)?.kind === 'delete_flow') return { kind: 'status', deleted: deleted.size }
    return
  }
}

const STATUS_LOOKBACK_ENTRIES = 12
const Deletion = z.object({ deleted: z.string().min(1) })

function isStatus(text: string) {
  const question = text.trim().replace(/[，,？?！!\s]/gu, '')
  return (
    /(?:吗|呢|了)$/u.test(question) &&
    /^(?:然后呢?|那|你|到底|现在|刚才|继续|已经|做(?:了|完了?)?吗|删(?:了|完了?)?吗|怎么样了|进度呢)+$/u.test(question)
  )
}

function requestedChange(store: Store, botId: string, request: Request): Action | undefined {
  const text = request.text.trim().replace(/^(?:(?:请你?|麻烦你?|帮我|给我|现在|立刻|马上|please\b)\s*)+/iu, '')
  if (
    /[?？]|别|不要|不删|不用|暂缓|暂不|保留|除了|如果|假如|先问|怎么|如何|解释|举例|翻译|示例|模拟|演示|只看|只读|是否|教程|\b(?:if|except|keep|not|never|how|translate|example|don't)\b/iu.test(
      text,
    )
  )
    return
  let subject = text
  let at = request.at
  if (request.quote) {
    const [source] = store.range(botId, request.quote.seq, request.quote.seq)
    const ask = source && askOf(source)
    if (ask?.kind !== 'question' || ask.question.task || !ask.question.answers.includes(request.text.trim())) return
    subject = ask.question.question
    at = source.at
  }
  if (/^(?:新建|创建|添加|建立|设置).{0,16}(?:定时|例行)任务|^create (?:a )?(?:routine|scheduled task)\b/iu.test(text))
    return { kind: 'create_routine' }
  if (!/流程|\b(?:work)?flows?\b/iu.test(subject)) return
  if (/^(?:保存|存成|存为|存下|新增|新建|创建|(?:把|将).{1,100}(?:保存|存成|存为|存下)|(?:save|create)\b)/iu.test(text))
    return { kind: 'save_flow' }
  if (!/^(?:删|移除|(?:把|将).{1,100}(?:删|移除)|(?:delete|remove)\b)|(?:删(?:掉|除)?|移除)[。！!]*$/iu.test(text))
    return
  const targets = namedFlows(text, store.get().bots[botId].flows)
  return { kind: 'delete_flow', targets: targets.every((flow) => flow.updatedAt <= at) ? targets : [] }
}

function namedFlows(text: string, flows: Flow[]) {
  const names = text.toLowerCase()
  const exact = flows.filter(
    (flow) => names.includes(`「${flow.name.toLowerCase()}」`) || names.includes(`(flow:${flow.id})`),
  )
  const count = /([一二两三四五六七八九十]|\d+)\s*[条个]/u.exec(text)?.[1]
  if (!count) return exact.length === 1 ? exact : []
  const total = Number(count) || '零一二三四五六七八九十'.indexOf(count.replace('两', '二'))
  if (exact.length === total) return exact
  const labels = new Set(names.match(/[a-z][a-z\d_.-]+|\d+[a-z][a-z\d_.-]*/gu))
  const matched = new Set<string>()
  const targets = flows.filter((flow) => {
    const label = /^[a-z\d][a-z\d_.-]+(?=\s|[（(]|$)/iu.exec(flow.name)?.[0].toLowerCase()
    if (!label || !labels.has(label)) return false
    matched.add(label)
    return true
  })
  return targets.length === total && matched.size === labels.size ? targets : []
}
