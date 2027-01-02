// @vitest-environment node
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, expect, it } from 'vitest'
import { TaskEvidence } from '../shared/taskEvidence'
import { taskEvidence, taskTargets } from './taskEvidence'
import { createWorkspace, type Workspace } from './workspace'

let workspace: Workspace
beforeEach(() => {
  workspace = createWorkspace(fs.mkdtempSync(path.join(os.tmpdir(), 'task-evidence-')))
})
afterEach(() => fs.rmSync(workspace.root, { recursive: true }))

const file = 'report.md'
const expected = { files: [file] }
const task = { title: '报告', createdAt: 123, evidence: expected }

it.each([
  {},
  { files: [] },
  { files: ['   '] },
  { tools: ['set_status'] },
  { github: { repository: 'org/project' } },
  { github: { repository: '../secret', pullNumber: 1 } },
])('rejects a vacuous or invalid completion check %j', (input) => {
  expect(TaskEvidence.safeParse(input).success).toBe(false)
})

it('does not accept an unchanged library file as the result of a successful unrelated command', () => {
  workspace.write(file, 'existing')
  const evidence = taskEvidence(task, '保存', workspace)
  evidence.record('run_command', { command: 'echo OK' }, 'OK')
  expect(evidence.missing()).toBe(file)
})

it('accepts a command that created the actual target in the library', () => {
  const evidence = taskEvidence(task, '保存', workspace)
  workspace.write(file, 'saved')
  evidence.record('run_command', { command: 'generate' }, 'OK')
  expect(evidence.missing()).toBeUndefined()
})

it('does not accept a write receipt for a file deleted before delivery', () => {
  const evidence = taskEvidence(task, '保存', workspace)
  evidence.record('write_file', { path: file }, { written: workspace.write(file, 'saved') })
  fs.unlinkSync(workspace.resolve(file))
  expect(evidence.missing()).toBe(file)
})

it('does not allow a declared file to silently replace a different explicit target in the brief', () => {
  const evidence = taskEvidence(task, '保存到 required.md', workspace)
  evidence.record('write_file', { path: file }, { written: workspace.write(file, 'saved') })
  expect(evidence.missing()).toBe('required.md')
})

it('checks the correct path on an edit outside the library after receiving the matching tool result', () => {
  const library = createWorkspace(path.join(workspace.root, 'library'))
  const target = workspace.resolve(file)
  const evidence = taskEvidence({ ...task, evidence: { files: [target] } }, '改文件', library)
  workspace.write(file, 'confirmed')
  evidence.record('edit_file', { path: target }, { edited: target })
  expect(evidence.missing()).toBeUndefined()
})

it.each(['run_command', 'run_coding_agent', 'server__render'])(
  'checks output from %s outside the library only after an actual read of the changed file',
  (tool) => {
    const library = createWorkspace(path.join(workspace.root, 'library'))
    const target = workspace.resolve(file)
    const evidence = taskEvidence({ ...task, evidence: { files: [target] } }, '改文件', library)
    workspace.write(file, 'confirmed')
    evidence.record(tool, {}, 'Done')
    evidence.record('read_file', { path: 'another.md' }, 'confirmed')
    expect(evidence.missing()).toBe(target)
    evidence.record('read_file', { path: target }, 'confirmed')
    expect(evidence.missing()).toBeUndefined()
  },
)

it('does not accept an unchanged pre-existing external file even if read back', () => {
  const library = createWorkspace(path.join(workspace.root, 'library'))
  const target = workspace.resolve(file)
  workspace.write(file, 'stale')
  fs.utimesSync(target, 0, 0)
  const evidence = taskEvidence({ ...task, evidence: { files: [target] } }, '改文件', library)
  evidence.record('run_coding_agent', {}, 'Done')
  evidence.record('read_file', { path: target }, 'stale')
  expect(evidence.missing()).toBe(target)
})

it.each([
  ['把结论保存到 result.md', 'result.md'],
  ['把报告写入 `日报/报告.md`', '日报/报告.md'],
  ['Create result.txt', 'result.txt'],
  ['Save the analysis to report.csv.', 'report.csv'],
  ['请帮我写入文件 report.md', 'report.md'],
  ['请保存为“日报 1.md”', '日报 1.md'],
  ['执行命令 npm test', 'run_command'],
  ['发布 GitHub Release v1.2.3', 'v1.2.3'],
  ['合并 PR #1697 并触发 release.yml', '#1697'],
  ['Trigger release.yml', 'release.yml'],
])('checks explicit actions in older briefs without declared targets: %s', (brief, missing) => {
  const evidence = taskEvidence({ ...task, evidence: undefined }, brief, workspace)
  evidence.record('set_status', { text: '已完成' }, { ok: true })
  expect(evidence.missing()).toContain(missing)
})

it.each([
  '解释如何写入 report.md，不要动文件',
  '分析一下合并 PR #12 的风险',
  '禁止合并 PR #1697 或触发 release.yml',
  '只读检查，写一份报告，不要写入 report.md',
  '写份日报，分三段',
  'What happens when I write report.md?',
  'Do not trigger release.yml',
  '核对 report.md 和 data.json 是否一致',
  '修改 v1.2.3 的发布说明草稿',
  'Write an example showing how to navigate to https://example.org',
  '写入文件的 API 是什么？',
  '合并 PR #1697 有什么风险？',
  '合并 PR #1697 需要哪些权限，列出清单，不实际执行。',
  '如果在 org/project 合并 PR #1697 并触发 release.yml，需要什么权限？',
  '合并 PR #1697 后会发生什么，只要分析。',
  'Trigger release.yml only as an example, do not execute.',
  '触发 release.yml 的前提条件是什么？',
  '生成 report.md 的内容即可，不要写文件',
])('allows text-only analysis without inventing a requirement for %s', (brief) => {
  expect(taskEvidence({ ...task, evidence: undefined }, brief, workspace).missing()).toBeUndefined()
})

it.each([undefined, { tools: ['run_command'] }])(
  'distinguishes a failed push from unrelated successes with %j',
  (evidence) => {
    const check = taskEvidence({ ...task, evidence }, '推送修复到远程', workspace)
    check.record('run_command', { command: 'git status' }, 'clean')
    check.record('run_command', { command: 'git push' }, undefined)
    check.record('run_command', { command: 'git status' }, 'clean')
    check.record('list_files', {}, [])
    expect(check.missing('已成功推送。')).toBe('run_command')
    expect(check.missing('推送失败，以下是分析。')).toBeUndefined()
    check.record('run_command', { command: 'git push' }, 'ok')
    expect(check.missing('已成功推送。')).toBeUndefined()
  },
)

it.each(['已合并并触发。', '已推送。', '已发布。', '执行完成。'])(
  'requires actual work behind a specific claim %s',
  (claim) => {
    const check = taskEvidence({ ...task, evidence: undefined }, '处理剩余事项', workspace)
    expect(check.missing(claim)).toBeDefined()
    check.record('set_status', {}, { ok: true })
    check.record('list_files', {}, [])
    expect(check.missing(claim)).toBeDefined()
  },
)

it.each(['已完成发布前风险分析。', '已完成合并方案的说明。', '如果已发布，就检查产物。', '未确认是否已合并。'])(
  'does not block an analytical outcome mentioning an action: %s',
  (text) => {
    const check = taskEvidence({ ...task, evidence: undefined }, '分析发布风险', workspace)
    expect(check.missing(text)).toBeUndefined()
  },
)

it('accepts a direct read of the right repository for a legacy task only when both commitments are proven', () => {
  const check = taskEvidence(
    { ...task, evidence: undefined },
    '在 org/project 合并 PR #1697 并触发 release.yml',
    workspace,
  )
  const sha = 'b'.repeat(40)
  const pull = JSON.stringify({
    merged: true,
    number: 1697,
    base: { ref: 'main' },
    head: { sha: 'a'.repeat(40) },
    merge_commit_sha: sha,
  })
  const run = JSON.stringify({
    id: 12,
    path: '.github/workflows/release.yml',
    event: 'workflow_dispatch',
    created_at: '2020-12-31T08:16:39Z',
    head_branch: 'main',
    head_sha: sha,
  })
  expect(check.missing('已合并并触发。')).toContain('1697')
  check.record('run_command', { command: 'gh api repos/org/other/pulls/1697' }, pull)
  expect(check.missing('已合并并触发。')).toContain('1697')
  check.record('run_command', { command: 'gh api repos/org/project/pulls/1697' }, pull)
  expect(check.missing('已合并并触发。')).toContain('release.yml')
  check.record('run_command', { command: 'gh api repos/org/project/actions/runs/12' }, run)
  expect(check.missing('已合并并触发。')).toBeUndefined()
  expect(check.missing('构建成功。')).toContain('release.yml')
})

it('does not count an unrelated command as execution of the requested command', () => {
  const evidence = taskEvidence({ ...task, evidence: undefined }, '执行命令 npm test', workspace)
  evidence.record('run_command', { command: 'echo OK' }, 'OK')
  expect(evidence.missing()).toBe('run_command')
  evidence.record('run_command', { command: 'npm test' }, 'all passed')
  expect(evidence.missing()).toBeUndefined()
})

const missingTimeout = { error: 'Error: 命令失败，退出码 127：\n/bin/sh: timeout: command not found\n' }

it.each(['ls -l /tmp', "/bin/sh -c 'ls /tmp && pwd'", 'python3 check.py'])(
  'recognizes a successful read-only retry of %s after the timeout executable was missing',
  (command) => {
    const check = taskEvidence({ ...task, evidence: undefined }, '这是一次【只读摸底】', workspace)
    check.record('run_command', { command: 'timeout 90 ' + command }, missingTimeout)
    check.record('run_command', { command }, 'rows')
    expect(check.missing('摸底已完成。')).toBeUndefined()
    expect(check.commandFailure()).toBeUndefined()
  },
)

it.each([
  'echo python3 check.py',
  'python3 check.py --other',
  'python3 wrapper.py 90 "python3 check.py"',
  'python3 check.py || true',
])('does not treat %s as proof that the original read ran', (command) => {
  const check = taskEvidence({ ...task, evidence: undefined }, '只读核对数据', workspace)
  check.record('run_command', { command: 'timeout 90 python3 check.py' }, missingTimeout)
  check.record('run_command', { command }, 'OK')
  expect(check.missing('摸底已完成。')).toBe('run_command')
})

it.each([
  ['只读核对数据', { error: 'Error: 命令失败，退出码 124' }],
  ['只读核对数据', { error: 'Error: 命令失败，退出码 127：\n/bin/sh: other: command not found' }],
  ['执行命令 timeout 90 python3 check.py', missingTimeout],
  ['核对并修改配置', missingTimeout],
])(
  'does not substitute an unwrapped command when the evidence does not establish a read-only retry (%s)',
  (brief, output) => {
    const check = taskEvidence({ ...task, evidence: undefined }, brief, workspace)
    check.record('run_command', { command: 'timeout 90 python3 check.py' }, output)
    check.record('run_command', { command: 'python3 check.py' }, 'OK')
    expect(check.missing('已完成。')).toBe('run_command')
  },
)

it('keeps an unverified operation outstanding even when the conclusion avoids success keywords', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '推送修复到远程', workspace)
  check.record('run_command', { command: 'git push' }, { error: 'failed' })
  check.record('run_command', { command: 'git status' }, 'clean')
  expect(check.missing('结果如下。')).toBe('run_command')
})

it('counts commands alone and discloses only the exit code and the number of later successful commands', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '只读核对', workspace)
  check.record('run_command', { command: 'pwd' }, 'workspace')
  check.record('set_status', { text: '查询中' }, { ok: true })
  check.record('run_command', { command: 'timeout 90 python3 check.py' }, missingTimeout)
  check.record('run_command', { command: 'second --secret' }, { error: 'Error: 命令失败，退出码 1：\nsecret' })
  check.record('read_file', { path: 'result.txt' }, 'results')
  check.record('run_command', { command: 'another' }, 'OK')
  expect(check.commandFailure()).toEqual({ attempt: 2, laterSuccesses: 1, exitCode: 127, isTimeoutMissing: true })
  check.record('run_command', { command: 'python3 check.py' }, 'OK')
  expect(check.commandFailure()).toEqual({ attempt: 3, laterSuccesses: 2, exitCode: 1, isTimeoutMissing: false })
  check.record('run_command', { command: 'second --secret' }, 'OK')
  expect(check.commandFailure()).toBeUndefined()
})

it('does not associate another failed command with a required command that was never attempted', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '执行命令 npm test', workspace)
  check.record('run_command', { command: 'probe' }, missingTimeout)
  expect(check.missing('已完成。')).toBe('run_command')
  expect(check.commandFailure()).toBeUndefined()
})

it('does not parse an embedded diagnostic from an arbitrary tool error', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '只读核对', workspace)
  check.record('run_command', { command: 'timeout 90 probe' }, { error: 'unknown\n' + missingTimeout.error })
  expect(check.commandFailure()).toEqual({ attempt: 1, laterSuccesses: 0, isTimeoutMissing: false })
})

it('does not remove an explicit timeout requirement after a successful unwrapped inspection', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '只读核对。执行命令 timeout 90 ls', workspace)
  check.record('run_command', { command: 'timeout 90 ls' }, missingTimeout)
  check.record('run_command', { command: 'ls' }, 'one row')
  expect(check.missing('已完成。')).toBe('run_command')
  expect(check.commandFailure()).toMatchObject({ attempt: 1, laterSuccesses: 1 })
})

it('does not carry a read-only exception into an amended operation', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '做一次纯只读检查', workspace)
  check.amend('把数据发布出去')
  check.record('run_command', { command: 'timeout 90 publish' }, missingTimeout)
  check.record('run_command', { command: 'publish' }, 'ok')
  expect(check.missing('已发布。')).toBe('run_command')
})

it('does not turn a failed read-only probe into a required operation for a text answer', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '说明已有信息', workspace)
  check.record('read_file', { path: 'missing.md' }, { error: 'missing' })
  expect(check.missing('本轮无变化。')).toBeUndefined()
})

it('keeps an explicit workflow requirement when only the PR was declared', () => {
  const github = { repository: 'org/project', pullNumber: 1697 }
  const evidence = taskEvidence(
    { ...task, evidence: { github } },
    '合并 PR #1697 并在 main 触发 release.yml',
    workspace,
  )
  evidence.record(
    'run_command',
    { command: 'gh api repos/org/project/pulls/1697' },
    JSON.stringify({
      merged: true,
      number: 1697,
      base: { ref: 'main' },
      head: { sha: 'a'.repeat(40) },
      merge_commit_sha: 'b'.repeat(40),
    }),
  )
  expect(evidence.missing()).toContain('release.yml')
})

it('honors a delivered file withdrawal without applying stale output or tool checks', () => {
  const evidence = taskEvidence(
    { ...task, evidence: { files: [file], tools: ['write_file'] } },
    '保存为 report.md',
    workspace,
  )
  evidence.amend('先不要写文件')
  expect(evidence.missing()).toBeUndefined()
})

it('replaces a file requirement only when the actual delivered amendment replaces it', () => {
  const evidence = taskEvidence(task, '保存为 report.md', workspace)
  evidence.amend('写得简洁些')
  expect(evidence.missing()).toBe(file)
  evidence.amend('改为保存到 updated.md')
  evidence.record('write_file', { path: file }, { written: workspace.write(file, 'saved') })
  expect(evidence.missing()).toBe('updated.md')
  evidence.record('write_file', { path: 'updated.md' }, { written: workspace.write('updated.md', 'saved') })
  expect(evidence.missing()).toBeUndefined()
})

it('verifies an explicit tool result and rejects unrelated tools, errors and failed MCP output', () => {
  const evidence = taskEvidence({ ...task, evidence: { tools: ['browser__click'] } }, '确认', workspace)
  evidence.record('set_status', {}, { ok: true })
  evidence.record('browser__open', {}, { ok: true })
  evidence.record('browser__click', {}, { error: 'failed' })
  evidence.record('browser__click', {}, { isError: true, content: [] })
  expect(evidence.missing()).toBe('browser__click')
  evidence.record('browser__click', {}, { ok: true })
  expect(evidence.missing()).toBeUndefined()
})

it.each([
  '在 org/a 合并 PR #11。在 org/b 触发 release.yml。',
  '在 org/a 合并 PR #11，并在 org/b 触发 release.yml。',
  'In org/a merge PR #11. In org/b trigger release.yml.',
  '在 org/project 合并 PR #11。在 org/project 合并 PR #12。',
  '在 org/project 合并 PR #11 和 PR #12。',
  '在 org/project 触发 test.yml。在 org/project 触发 release.yml。',
])('requires a split before dispatching ambiguous GitHub targets in %s', (brief) => {
  expect(() => taskTargets(brief, undefined)).toThrow()
})

it('refuses a declared branch that disagrees with the requested workflow before dispatch', () => {
  const github = { repository: 'org/project', workflow: 'release.yml', branch: 'staging' }
  expect(() => taskTargets('在 main 分支触发 release.yml', { github })).toThrow()
})

it('does not let the model omit the original user branch from the brief or evidence', () => {
  const github = { repository: 'org/project', workflow: 'release.yml' }
  expect(taskTargets('触发 release.yml', { github }, '在 org/project 的 main 分支触发 release.yml')).toMatchObject({
    github: { ...github, branch: 'main' },
  })
})

it('does not count an unrelated read as support for a first-person claim of external action', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '只读核对 PR #1697 的状态', workspace)
  check.record('read_file', { path: 'result.txt' }, '检查完成')
  expect(check.missing('我已合并 PR #1697。')).toBeDefined()
})

it('keeps a slash in a branch name distinct from the repository', () => {
  const github = { repository: 'org/project', workflow: 'release.yml' }
  expect(taskTargets('在 feature/next 分支触发 release.yml', { github })).toMatchObject({
    github: { ...github, branch: 'feature/next' },
  })
})

it('keeps a period inside a requested command when splitting GitHub action sentences', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '执行命令 git diff . --stat', workspace)
  check.record('run_command', { command: 'git diff . --stat' }, 'summary')
  expect(check.missing()).toBeUndefined()
})

it('rejects losing the only branch instruction when both the brief and evidence omit a repository', () => {
  expect(() => taskTargets('触发 release.yml', undefined, '在 main 分支触发 release.yml')).toThrow()
})

it('checks the branch before a workflow command even when the repository is unspecified', () => {
  const check = taskEvidence({ ...task, evidence: undefined }, '在 main 分支触发 release.yml', workspace)
  expect(check.github).toMatchObject({ branch: 'main', workflow: 'release.yml' })
})
