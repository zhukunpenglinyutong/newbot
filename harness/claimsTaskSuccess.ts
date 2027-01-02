export function claimsTaskSuccess(text: string): boolean {
  for (const statement of taskStatements(text, true)) if (statement.kind === 'success') return true
  return false
}

export function claimsExternalAction(text: string) {
  for (const statement of taskStatements(text, true))
    if (statement.kind === 'success' && EXTERNAL_ACTION.test(statement.text)) return true
  return false
}

export function queriedTaskId(text: string, active: () => { id: string; title: string }[]) {
  if (!/进度|状态|进展|做到哪|怎么样|如何了|结束了?吗|完成了?吗|还在跑|\b(?:status|progress|how is)\b/iu.test(text))
    return
  if (/重跑|重开|重启|再跑|新建|重新|\b(?:rerun|restart|retry)\b/iu.test(text)) return
  const identifier = taskIdIn(text)
  if (identifier) {
    if (!TASK_ID.test(text.slice(identifier.index + identifier[0].length))) return identifier[0]
    return
  }
  const match = /^(?:请|查一下|查看|这个|那个|当前|后台|the |current )*([^，。！？,!?]*?)(?:任务|\btask\b)/iu.exec(
    text.trim(),
  )
  if (!match) return
  const subject = match[1].trim().toLowerCase()
  const candidates = active().filter((task) => !subject || task.title.toLowerCase().includes(subject))
  return candidates.length === 1 ? candidates[0].id : null
}

export function* taskStatements(text: string, isCheckingSuccess: boolean) {
  for (const block of text.split(/(```[^]*?(?:```|$))/u)) {
    if (block.startsWith('```')) {
      yield { kind: 'ordinary', text: block }
      continue
    }
    for (const sentence of sentences(block))
      yield { kind: announcement(sentence, isCheckingSuccess) ?? 'ordinary', text: sentence }
  }
}

export function mayClaimTask(text: string, delta: string, isCheckingSuccess: boolean) {
  const recent = text.slice(-delta.length - CLAIM_LOOKBACK_CHARS)
  return Boolean(taskIdIn(recent) || claimIn(recent.replace(/[*_`]/gu, ''), isCheckingSuccess))
}

export function endsWithLookup(text: string): boolean {
  const tail = text.slice(-256).trimEnd().replace(/[*_]/gu, '')
  const sentence = tail
    .split(/[。！？!?\n]|\.\s/u)
    .filter(Boolean)
    .at(-1)
    ?.trim()
  if (!sentence || /[？?]$/u.test(tail) || /[:：].+|如果|等你|假如|确认后|\bif\b/iu.test(sentence)) return false
  if (/(?:发现|显示|结果是|查到的|核实后|明天|稍后再|\b(?:tomorrow|later|found)\b)/iu.test(sentence)) return false
  if (
    /[，,](?!\s*(?:我|看有没有|把|稍等|请稍等|稍后告诉你|查完|等一下|然后|给你))/u.test(
      sentence.replace(/^(?:好(?:的)?|稍等|请稍等)[，,]\s*/u, ''),
    )
  )
    return false
  return (
    /^(?:(?:好(?:的)?|稍等|请稍等)[，,]\s*)?(?:让我|我|马上|现在)(?:会|现在|这就|马上|立刻|就|先|再|来|帮你|给你|去)*(?:(?:把|将).{0,60}?(?:读出来|调出来|拉出来|查出来|列出来|列清楚)|(?:看一下|看看|查看|查一下|查询|查(?=[，,:：]|$)|调取|核查|读取|读一下|核对|检查|翻一下|回看|列一下|列出来|列清楚|查阅))(?!了|过|后)/u.test(
      sentence,
    ) || /^(?:let me|i(?:['’]ll| will)) (?:now )?(?:check(?! in\b)|read|look up|review|pull up|list)\b/iu.test(sentence)
  )
}

function taskIdIn(text: string) {
  const match = TASK_ID.exec(text)
  if (!match || /\d/u.test(match[0]) || /任务|\btask\b/iu.test(text)) return match
}

const CLAIM_LOOKBACK_CHARS = 160
const QUOTED = /「[^「」]*」|“[^“”]*”|"[^"]*"|`[^`]*`/gu
const SENTENCE_PART = new RegExp(QUOTED.source + String.raw`|([。！？!?\n]|\.\s)`, 'gu')
const TASK_ID = /\bt(?:(?=[a-z0-9]*\d)[a-z0-9]{8,}|[a-z]{8,12})\b/iu
const CONDITION =
  /如果|假如|比如|例如|举例|示例|只要|一旦|等你|需要你|你点?同意|确认后|完成后|通过后|回我一句|说一声|的话|以后|之后再|可以|\b(?:if|once|when|example|can|could)\b/iu
const NEGATIVE =
  /不要|不能|没有|并未|还没|并不|不会|先别|无法确认|尚未|未能|不确定|未核实|未确认|不清楚|\b(?:not|never|cannot|unverified|unclear|whether)\b|n['’]t\b/iu
const EXISTING =
  /上一轮|上次|昨天|之前|此前|(?:还有|现在有|目前有|已有).{0,10}任务|\b(?:last|previous|existing|recurring|scheduled) task\b|\b(?:yesterday|previously|last (?:week|month|year))\b/iu
const TASK_STATUS =
  /(?<!例行|定时|计划|周期)任务\s*(?:已(?:经)?(?:开|启动|建立|建好|创建|派出|派发|发起|安排|在(?:执行|运行|跑|排队)|排队|入队)|开好|开了|开始了|启动了|正在(?:执行|运行|跑)|排队中)/u
const CREATED =
  /(?:已(?:经)?|我(?:这就|现在|就|会|来|先)?|现在|马上|这就|立即|立刻)(?:就)?(?:开|建|创建|启动|派发|安排|发起)(?:好|了)?[一二三四五六七八九十两\d个件项]{0,6}(?:后台|子)?任务/u
const DISPATCHED =
  /(?:开|建|创建|启动|派发|安排|发起)(?:好|了)[一二三四五六七八九十两\d个件项]{0,6}(?:后台|子)?任务|已经?(?:安排好了|派出去了|开工)(?:[，。！\s]|$)/u
const ACTION =
  /(?:我|现在|马上|立刻|已经?|这就|^|[，,])(?:现在|就|马上|立即|这就)?(?:开始执行|派单|派出去|开工)|(?:现在|马上|立刻|这就)(?:就)?(?:派给|执行)|我(?:现在就?|马上|这就|先)?去(?:跑(?!步)|做(?=[，。！\s]|$)|执行|处理|合并|触发|发版)/u
const BACKGROUND = /(?:已经?|正在|我在|马上|这就|现在)(?:开始|安排)?在?后台(?:执行|处理|跑|运行|启动)/u
const LOOKUP = /我(?:现在|马上|这就|先)?去查|查完告诉你/u
const ENGLISH_TASK =
  /\b(?:i(?:['’]ve| have| already| just|['’]m| am)? (?:started|launched|dispatched|scheduled|queued|starting|running) (?:the |a |your |an )?(?:background )?task|task(?:\s+t[a-z0-9]+)?(?: has been| is| was)?\s+(?:started|launched|running|dispatched|queued)|it is running in the background)\b/iu
const ENGLISH_ACTION =
  /\bi(?:(?:['’]ll| will) (?:now )?(?:run (?:the command|it)|start (?:the |a )?(?:background )?task|check and (?:get back|report back))|(?:['’]m| am) (?:starting|running) it)\b/iu

const EXTERNAL_ACTION =
  /(?:已(?:经)?|成功)(?:合并|触发|发布|发版|推送|写入|修改|保存|上传|提交|部署|执行)|(?:合并|触发|发布|发版|推送|写入|修改|保存|上传|提交|部署|构建|执行)(?:成功|完成|通过|好了)|构建已通过|\b(?:merged|triggered|released|published|pushed|saved|uploaded|deployed|build (?:has )?passed)\b/iu
const SUCCESS =
  /(?:已(?:经)?|成功)(?:完成|成功|创建)|创建(?:成功|完成|好了)|写好了|搞定了|\b(?:was successful|succeeded|completed|written)\b/iu
const ANALYSIS =
  /(?:数据)?(?:分析|总结|说明|推理|整理)(?:已(?:经)?完成)|已(?:经)?完成(?:了)?(?:数据)?(?:分析|总结|说明|推理|整理)|\b(?:(?:analysis|summary) (?:is |was )?completed|completed (?:the )?(?:analysis|summary))\b/giu

function* sentences(block: string) {
  let start = 0
  for (const match of block.matchAll(SENTENCE_PART)) {
    if (!match[1]) continue
    const end = match.index + match[0].length
    yield block.slice(start, end)
    start = end
  }
  if (start < block.length) yield block.slice(start)
}

function announcement(sentence: string, isCheckingSuccess: boolean) {
  if (/^\s*>|[?？]\s*$/u.test(sentence)) return
  const plain = sentence
    .replace(QUOTED, (value) => {
      const inside = value.slice(1, -1).trim()
      return TASK_ID.exec(inside)?.[0] === inside ? inside : ''
    })
    .replace(/[*_]/gu, '')
  const first = plain.replace(/^\s*(?:可以|好的?|没问题)\s*[，,；;]\s*/u, '').split(/[，,；;]/u, 1)[0]
  if (CONDITION.test(first) || NEGATIVE.test(first) || EXISTING.test(first)) return
  return claimIn(plain, isCheckingSuccess)
}

function claimIn(plain: string, isCheckingSuccess: boolean) {
  if (isCheckingSuccess && (EXTERNAL_ACTION.test(plain) || SUCCESS.test(plain.replace(ANALYSIS, '')))) return 'success'
  if (
    taskIdIn(plain) &&
    /任务(?:号|编号|\s*id)|task\s*(?:id|number)|开出去了|已(?:经)?(?:开|启动|创建|派出|发起|排队)|正在(?:执行|运行)/iu.test(
      plain,
    )
  )
    return 'task'
  if (TASK_STATUS.test(plain) || CREATED.test(plain) || DISPATCHED.test(plain)) return 'task'
  if (ACTION.test(plain) || BACKGROUND.test(plain)) return 'task'
  if (ENGLISH_TASK.test(plain) || ENGLISH_ACTION.test(plain)) return 'task'
  if (LOOKUP.test(plain)) return 'lookup'
}
