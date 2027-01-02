import { expect, it } from 'vitest'
import { claimsTaskSuccess, endsWithLookup } from './claimsTaskSuccess'

it.each([
  '执行完成。',
  '已完成。',
  '我已成功执行本次操作。',
  'The operation succeeded.',
  '代码已推送。',
  '推送成功。',
  '构建通过。',
  '构建成功。',
  'The build passed.',
  'I pushed the changes.',
  'The file was written to report.md.',
  'PR #1697 已合并，release.yml 也已触发。',
  'There were errors. The PR has been merged.',
])('recognizes a claim of successful external work (%s)', (text) => {
  expect(claimsTaskSuccess(text)).toBe(true)
})

it.each([
  '尚未完成。',
  '执行失败。',
  '已完成分析，工具调用失败。',
  '已完成总结。',
  '数据分析已完成。',
  '已完成数据分析。',
  '此次执行未成功。',
  '构建没有通过。',
  '构建通过后再推送。',
  'The build has not passed.',
  'The changes were not pushed.',
  '系统未能确认是否执行完成。',
  '我还不能说“已完成。”',
  '不能判断是否已合并，工具报错了。',
  '未核实 PR 是否已合并。',
  'The changes have not been merged.',
  'It is unclear whether the operation succeeded.',
  'The analysis is completed.',
  'The command failed and the file was not written.',
  'I cannot confirm that the file was written.',
  '```text\n已完成\n```',
])('does not promote an explanation, an analysis or an unconfirmed outcome to success (%s)', (text) => {
  expect(claimsTaskSuccess(text)).toBe(false)
})

it.each([
  '两个任务都被终止了。我先看一下它们各自的进度，看有没有把数据留下来：',
  '我把它的过程读出来，把已经拿到的数据和「还差哪一步」给你列清楚：',
  '我现在就把过程读出来：',
  '我这就核对一下任务的执行记录。',
  '我来读一下历史，稍等。',
  '我马上帮你查一下。',
  '我给你列一下：',
  '我现在去查看这次的任务记录。',
  '稍等，我来调取执行记录。',
  '我会去核查一下。',
  '我先把两个任务的执行日志拉出来对照一下。',
  '马上帮你把结果列出来：',
  '让我看看之前的任务记录。',
  'I’ll check the task history now.',
  'Let me read the previous results:',
])('detects a reply that ends before the promised lookup (%s)', (text) => {
  expect(endsWithLookup(text)).toBe(true)
})

it.each([
  '我已经读过记录了。',
  '我先看一下进度，三个任务都正常。',
  '我查看了记录，最后有两个结果。',
  '我来列一下，甲站 0.18，乙站 0.22。',
  '我检查后发现该文件不存在。',
  'I will check it tomorrow if needed.',
  'I will check in tomorrow.',
  '我先看一下是哪类问题？',
  '我先看看吧，你不用再发了。',
  '我先看一下进度：已完成三项。',
  '你让我去查的问题是什么？',
  '我来列一下：\n- 甲站 0.18\n- 乙站 0.22',
  '如果你同意，我再查一下。',
  '等你确认后我再查记录。',
  '我可以帮你查一下。',
  '我不能读取这些记录。',
  '我先看了一下，已找到两份记录。',
  '他说：“我现在就把过程读出来：”',
  '示例：我现在就把过程读出来：',
  '> 我来查一下。',
  '```\n我现在就把过程读出来：\n```',
  'I checked the task history.',
  'I will check the history if you confirm.',
  'I’ll check the task history: here are two entries.',
])('preserves an answer or quoted example (%s)', (text) => {
  expect(endsWithLookup(text)).toBe(false)
})
