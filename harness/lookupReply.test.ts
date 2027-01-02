// @vitest-environment node
import { afterEach, beforeEach, expect, it } from 'vitest'
import { strings } from '../shared/strings'
import { lookupReply } from './lookupReply'
import { createStore, type Store } from './store'

let store: Store
const id = 'tmyb9xxqrzp4xx'
const reason = strings().harness.tasks.unverified('run_command')
const report = '甲站 0.18，乙站 0.22。'
beforeEach(() => {
  store = createStore(':memory:')
  store.syncRoster([{ id: 'chief', name: '主管' }])
  store.saveTask({
    id,
    botId: 'chief',
    requestedBy: 'chief',
    title: '核对',
    source: { kind: 'chat' },
    status: 'failed',
    statusText: '',
    failureReason: reason,
    createdAt: 1,
  })
  store.append('chief', { kind: 'task-result', taskId: id, title: '核对', text: reason, status: 'failed' })
  store.append(id, { kind: 'bot', text: report })
})
afterEach(() => store.close())

function answer(text: string, quote?: number) {
  return lookupReply(store, 'chief', [
    store.append('chief', { kind: 'user', text, quote: quote ? { seq: quote, text: '内容' } : undefined }),
  ])
}

it('shows a recorded command failure and later successful calls for an older task without copying tool details', () => {
  const command = { kind: 'tool', at: 1, tool: 'run_command', target: 'timeout 90 ls secret', endedAt: 2 } as const
  store.saveProcess({
    taskId: id,
    dropped: 0,
    steps: [
      { ...command, error: 'Error: 命令失败，退出码 127：\n/bin/sh: timeout: command not found\nprivate' },
      { ...command, error: null },
      { ...command, error: null },
    ],
  })
  const text = answer('你倒是列呀')
  expect(text).toContain('127')
  expect(text).toContain('timeout')
  expect(text).toContain('2 次')
  expect(text).not.toMatch(/private|secret/)
  expect(text).toContain(report)
})

it('reads an explicitly named old task without scanning earlier conversations', () => {
  for (let i = 0; i < 40; i++) store.append('chief', { kind: 'bot', text: '无关' })
  expect(answer('你倒是列呀')).not.toContain(report)
  expect(answer('请列出任务 ' + id + ' 的过程')).toContain(report)
})

it('rejects unrelated topics or results from a different task', () => {
  expect(answer('你看最近上传失败的文件有哪些？')).not.toContain(report)
  expect(answer('这次失败的任务 tmyb9xxqrzp400 的记录呢？')).not.toContain(report)
  expect(answer('你倒是列呀')).not.toContain(report)
})

it('does not silently fall back to another result if the quoted message has been deleted', () => {
  store.append('chief', { kind: 'bot', text: '第一条' })
  store.deleteMessages('chief', [2])
  expect(answer('你倒是列呀', 2)).not.toContain(report)
})

it('does not disclose an earlier paragraph if the last one was deleted', () => {
  store.append(id, { kind: 'bot', text: '末段' })
  store.deleteMessages(id, [2])
  expect(answer('你倒是列呀')).not.toContain(report)
})

it('keeps bounded literal rows and discards executable content, credentials and unsupported claims', () => {
  const rows = [
    report,
    '发布已完成，共 3 项。',
    'Token 12345',
    '```',
    '不可摘录 42',
    '```',
    '[图片](https://example.com/1)',
    '未核实 ' + 'x'.repeat(300),
    '缺少第三站',
    ...Array.from({ length: 100 }, (_, i) => '备注 ' + i),
  ]
  store.append(id, { kind: 'bot', text: rows.join('\n') })
  const reply = answer('你倒是列呀')
  expect(reply).toContain(report)
  expect(reply).toContain('缺少第三站')
  expect(reply).not.toMatch(/发布已完成|Token|不可摘录|图片|xxx|备注 6/)
})

it('reports each unverified task in a delivery batch without mixing in user text', () => {
  const [first] = store.range('chief', 1, 1)
  const secondId = 'tsecond0001'
  store.saveTask({
    id: secondId,
    botId: 'chief',
    requestedBy: 'chief',
    source: { kind: 'chat' },
    title: '第二项',
    status: 'failed',
    failureReason: reason,
    statusText: '',
    createdAt: 2,
  })
  store.append(secondId, { kind: 'bot', text: '第二项未取到数据。' })
  const second = store.append('chief', {
    kind: 'task-result',
    taskId: secondId,
    title: '第二项',
    text: reason,
    status: 'failed',
  })
  const reply = lookupReply(store, 'chief', [first, second])
  expect(reply).toContain(report)
  expect(reply).toContain('第二项未取到数据。')
  const user = store.append('chief', { kind: 'user', text: '另一个问题' })
  expect(lookupReply(store, 'chief', [second, user])).not.toContain('第二项未取到数据。')
})

it('uses the actual verified result when it is the most recent task, never the earlier failed one', () => {
  const taskId = 'tdone000000'
  store.saveTask({
    id: taskId,
    botId: 'chief',
    requestedBy: 'chief',
    title: '第三站核对',
    status: 'done',
    statusText: '',
    createdAt: 2,
    source: { kind: 'chat' },
  })
  const text = '第三站 0.25。'
  store.append(taskId, { kind: 'bot', text })
  store.append('chief', { kind: 'task-result', taskId, title: '第三站核对', status: 'done', text })
  const reply = answer('你倒是列呀')
  expect(reply).toContain(text)
  expect(reply).toContain('已完成')
  expect(reply).not.toMatch(/甲站|待核实/)
})

it('keeps the data rows from both tables when numbered headings and notes compete for space', () => {
  const rows = [
    '## 1. 甲站',
    '| 名称 | 倍率 |',
    '| --- | --- |',
    '| 一 | 0.05 |',
    '| 二 | 0.16 |',
    '| 三 | 0.15 |',
    '| 四 | 0.02 |',
    '甲站已收集 4 条记录。',
    '第 1 次核对。',
    '## 2. 乙站',
    '| 名称 | 倍率 |',
    '| --- | --- |',
    '| 五 | 0.22 |',
    '| 六 | 0.18 |',
    '待核对 1 项。',
    '仍缺一项证据。',
  ]
  store.append(id, { kind: 'bot', text: rows.join('\n') })
  const reply = answer('你倒是列呀')
  for (const rate of ['0.05', '0.16', '0.15', '0.02', '0.22', '0.18']) expect(reply).toContain(rate)
  expect(reply).toContain('待核对 1 项。')
  expect(reply).toContain('仍缺一项证据。')
  expect(reply).not.toContain('第 1 次核对。')
  expect(reply).not.toContain('甲站已收集 4 条记录。')
})
