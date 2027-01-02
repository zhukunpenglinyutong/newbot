import fs from 'node:fs'
import { relative } from 'node:path'
import { z } from 'zod'
import { strings } from '../shared/strings'
import { TASK_EVIDENCE_MAX_ITEMS, TaskEvidence } from '../shared/taskEvidence'
import type { TaskProcess } from '../shared/taskProcess'
import { claimsExternalAction, claimsTaskSuccess } from './claimsTaskSuccess'
import { githubAction } from './githubAction'
import { githubEvidence } from './githubEvidence'
import type { Task } from './types'
import type { Workspace } from './workspace'

export function taskEvidence(
  task: Pick<Task, 'createdAt' | 'startedAt' | 'title' | 'evidence'>,
  brief: string,
  workspace: Workspace,
) {
  const { files, tools, github: declared } = task.evidence ?? {}
  const inferred = expectedOutputs(brief, declared)
  const { github } = inferred
  const startedAt = task.startedAt ?? task.createdAt
  const required = new Set([...(files ?? []), ...inferred.files])
  let targets = [...required].map((file) => fileCheck(file, workspace, startedAt))
  const pending = new Set(tools)
  const remote = github && githubEvidence(github, startedAt)
  let isRemoteChanged = false
  const failures = new Map<string, { name: string; command?: ReturnType<typeof failedCommand> }>()
  let commandAttempts = 0
  let successfulCommands = 0
  let canMatchUnwrappedRead = /^(?:(?:请|帮我)?(?:这是|做)?(?:一次)?【?纯?只读|(?:please )?read[- ]only\b)/iu.test(
    brief.trim(),
  )
  let hasOperation = false
  const isInspection =
    /^(?:请|帮我)?(?:只读|核对|查询|检查|预检|(?:please )?(?:read.only|verify|inspect|check)\b)/iu.test(brief.trim())
  let hasRead = false

  function amend(text: string | undefined) {
    if (!text) return
    canMatchUnwrappedRead = false
    const change = text.trim().replace(/[。.!！]+$/u, '')
    const revised = expectedOutputs(change.replace(/^(?:改为|改成|换成|改要求[:：])\s*/u, ''))
    if (revised.files.length) targets = revised.files.map((file) => fileCheck(file, workspace, Date.now()))
    if (withdrawsFiles(change)) {
      targets = []
      pending.delete('write_file')
      pending.delete('edit_file')
    }
    if (revised.commands.size) inferred.commands = revised.commands
    if (
      revised.pull ||
      revised.workflow ||
      revised.tag ||
      (github && /(?:#\d+|\.ya?ml\b|分支|仓库|版本号|发布|合并|触发|branch|workflow|release|merge)/iu.test(change))
    )
      isRemoteChanged = true
  }

  function record(name: string, input: unknown, output: unknown) {
    if (name === 'set_status') return
    const command = name === 'run_command' ? Command.safeParse(input).data?.command.trim() : undefined
    const operation = operationKey(name, input, workspace, command)
    if (name === 'run_command') commandAttempts++
    if (!isSuccess(name, output)) {
      failures.set(operation ?? name, {
        name,
        command: command ? failedCommand(command, output, commandAttempts, successfulCommands) : undefined,
      })
      return
    }
    failures.delete(operation ?? name)
    if (operation) hasOperation = true
    if (name === 'read_file' || name === 'fetch_url' || (name === 'run_command' && !operation)) hasRead = true
    if (name === 'run_command') {
      successfulCommands++
      if (command) inferred.commands.delete(command)
      if (command && canMatchUnwrappedRead) {
        for (const [key, failure] of failures) {
          if (failure.command?.retry === command && !inferred.commands.has(failure.command.line)) failures.delete(key)
        }
      }
    }
    pending.delete(name)
    remote?.record(name, input, output)
    if (targets.length) {
      const path = fileReceipt(name, input, output)
      for (const target of targets) target.record(name, path && workspace.locate(path))
    }
  }

  function missing(conclusion = ''): string | undefined {
    if (isRemoteChanged) return task.title
    if (inferred.pull && inferred.pull !== github?.pullNumber) return '#' + inferred.pull
    if (inferred.workflow && inferred.workflow !== github?.workflow) return inferred.workflow
    if (inferred.tag && inferred.tag !== github?.tag) return inferred.tag
    if (inferred.commands.size) return 'run_command'
    const outstanding =
      remote?.missing(conclusion) ??
      targets.find((target) => !target.isDelivered())?.file ??
      pending.values().next().value
    if (outstanding) return outstanding
    if (failures.size) {
      const claimsSuccess = claimsTaskSuccess(conclusion)
      const explainsFailure =
        /失败|未成功|\bfailed\b/iu.test(conclusion) && /分析|说明|解释|\b(?:analysis|explanation)\b/iu.test(conclusion)
      for (const [key, { name }] of failures) {
        if (remote && key.startsWith('github:')) continue
        if (key !== name && (claimsSuccess || (name === 'run_command' && !explainsFailure))) return name
        if (!hasOperation && !remote && claimsSuccess) return name
      }
    }
    if (!hasOperation && !remote && claimsExternalAction(conclusion)) {
      if (!isInspection || !hasRead || /(?:我|我们)(?:已|刚)|\b(?:I|we)\b/iu.test(conclusion)) return task.title
    }
  }

  function commandFailure() {
    for (const [key, { command }] of failures) {
      if (!command || (remote && key.startsWith('github:'))) continue
      if (inferred.commands.size && !inferred.commands.has(command.line)) continue
      if (!inferred.commands.size && key === 'run_command' && (hasOperation || remote)) continue
      const { attempt, exitCode, isTimeoutMissing } = command
      return { attempt, laterSuccesses: successfulCommands - command.successes, exitCode, isTimeoutMissing }
    }
  }

  const conditions = github ? { ...task.evidence, github } : task.evidence
  return {
    amend,
    record,
    missing,
    commandFailure,
    github:
      github ??
      (inferred.pull || inferred.workflow || inferred.tag
        ? { pullNumber: inferred.pull, workflow: inferred.workflow, branch: inferred.branch, tag: inferred.tag }
        : undefined),
    checkWrite: remote?.checkWrite,
    note: conditions ? verificationNote(conditions, remote?.note) : '',
  }
}

export function taskTargets(brief: string, evidence: TaskEvidence | undefined, request?: string) {
  const text = request && request !== brief ? brief + '\n' + request : brief
  const { github, branch, pull, workflow, tag } = expectedOutputs(text, evidence?.github)
  if (github) return { ...evidence, github }
  if (text !== brief && (pull || workflow || tag)) {
    const saved = expectedOutputs(brief)
    if (branch !== saved.branch || pull !== saved.pull || workflow !== saved.workflow || tag !== saved.tag)
      rejectTargets()
  }
  return evidence
}

const Command = z.object({ command: z.string() })
const CommandError = z.object({ error: z.string() })

function failedCommand(line: string, output: unknown, attempt: number, successes: number) {
  const error = CommandError.safeParse(output).data?.error ?? ''
  const prefix = /^(?:Error: )?命令失败，退出码 (\d{1,3})(?:：\r?\n|$)/u.exec(error)
  const exitCode = prefix ? Number(prefix[1]) : undefined
  const isTimeoutMissing =
    exitCode === 127 &&
    /^timeout[ \t]/u.test(line) &&
    /^(?:\/bin\/)?(?:sh|bash): (?:(?:line )?\d+: )?timeout: (?:command )?not found(?:\r?\n|$)/u.test(
      error.slice(prefix?.[0].length),
    )
  const retry = isTimeoutMissing
    ? /^timeout[ \t]+\d+[smhd]?[ \t]+((?:\/bin\/)?sh -c '[^']*'|[\w./-]+(?:[ \t]+[\w./:=-]+)*)$/u.exec(line)?.[1]
    : undefined
  return { line, attempt, successes, exitCode, isTimeoutMissing, retry }
}

export function recordedCommandFailure(process: TaskProcess) {
  if (process.dropped) return
  const calls = process.steps.filter((step) => step.kind === 'tool' && step.tool === 'run_command')
  const index = calls.findIndex((step) => step.kind === 'tool' && step.error)
  const first = calls[index]
  if (first?.kind !== 'tool' || !first.error) return
  const attempt = index + 1
  const { exitCode, isTimeoutMissing } = failedCommand(first.target ?? '', { error: first.error }, attempt, 0)
  const laterSuccesses = calls
    .slice(attempt)
    .filter((step) => step.kind === 'tool' && step.endedAt !== null && step.error === null).length
  return { attempt, laterSuccesses, exitCode, isTimeoutMissing }
}

function operationKey(name: string, input: unknown, workspace: Workspace, command?: string) {
  if (name === 'write_file' || name === 'edit_file') {
    const path = z.object({ path: z.string() }).safeParse(input).data?.path
    if (path) return 'file:' + workspace.locate(path)
  }
  if (name === 'run_command') {
    if (!command) return
    const github = githubAction(command)
    if (github) return 'github:' + github.key
    if (/^(?:git (?:status|diff|log|show)|gh (?:api|pr view|run view)|pwd|ls|echo)\b[^|;&\n]*$/.test(command)) return
    return 'command:' + command
  }
  if (name === 'run_coding_agent' || name.includes('__') || name === 'save_app' || name === 'update_app_data')
    return name + ':' + JSON.stringify(input)
}

function isSuccess(name: string, output: unknown) {
  if (output === null || output === undefined) return false
  if (name === 'fetch_url') return typeof output === 'string' && /^HTTP 2\d\d /u.test(output)
  if (typeof output !== 'object') return true
  return !(
    ('isError' in output && output.isError) ||
    ('error' in output && output.error) ||
    ('ok' in output && output.ok === false)
  )
}

function rejectTargets(): never {
  throw new Error(strings().harness.tasks.ambiguousTarget)
}

function uniqueTarget<T extends string | number>(left?: T, right?: T) {
  if (left !== undefined && right !== undefined && left !== right) rejectTargets()
  return left ?? right
}

function expectedOutputs(brief: string, declared?: TaskEvidence['github']) {
  const files: string[] = []
  const commands = new Set<string>()
  let { pullNumber: pull, workflow, tag, repository, branch } = declared ?? {}
  for (const line of brief.split(/[。！；;\n]|\.\s+(?=(?:in|merge|trigger|publish)\s)|(?<=[?？])/iu)) {
    const action = line.trim().replace(/^(?:请帮我|请|帮我|please\s+)\s*/iu, '')
    if (
      /[?？]$|需要哪些|会发生什么|只要分析|不(?:要|实际)?执行|(?:仅|只)(?:做)?(?:分析|解释)|\b(?:do not execute|only as an example)\b/iu.test(
        action,
      )
    )
      continue
    const file = !withdrawsFiles(action) && outputPath(action)
    if (file && files.length < TASK_EVIDENCE_MAX_ITEMS) files.push(file)
    const command = /^(?:执行命令|运行命令|run (?:the )?command)[:：\s]+(?:\x60([^\x60]+)\x60|([^，,]+))$/iu.exec(
      action,
    )
    if (command) commands.add((command[1] ?? command[2]).trim())
    const prefix =
      /^(?:在\s*|in\s+|仓库[：:\s]+|repository:\s*)(?:https:\/\/github\.com\/)?([\w.-]+\/[\w.-]+)[，,:：\s]+/iu.exec(
        action,
      )
    const location = prefix && !action.slice(prefix[0].length).trimStart().startsWith('分支') ? prefix : undefined
    const request = location ? action.slice(location[0].length).replace(/^的\s*/u, '在 ') : action
    const merge = /^(?:合并|merge)\s*(?:PR\s*)?(?:([\w.-]+\/[\w.-]+)\s*)?#(\d+)/iu.exec(request)
    if (merge) {
      pull = uniqueTarget(pull, Number(merge[2]))
      if (/#\d+/u.test(request.slice(merge[0].length))) rejectTargets()
    }
    const next = merge ? request.slice(merge[0].length).replace(/^[\s，,]*(?:并|后|and)\s*/iu, '') : request
    const dispatch =
      /^(?:在\s*([\w/.-]+)\s*(?:分支)?\s*)?(?:触发|trigger)\s*[\x60"']?([\w.-]+\.ya?ml)\b(?:\s+on\s+(?:branch\s+)?([\w/.-]+))?/iu.exec(
        next,
      )
    if (dispatch) {
      if (dispatch[1]?.includes('/') && !dispatch[0].includes('分支')) rejectTargets()
      branch = uniqueTarget(branch, uniqueTarget(dispatch[1], dispatch[3]?.replace(/\.$/u, '')))
      workflow = uniqueTarget(workflow, dispatch[2])
      if (/\.ya?ml\b/iu.test(next.slice(dispatch[0].length))) rejectTargets()
    }
    const release = /^(?:发布|publish)\s*(?:GitHub\s+)?Release\s+([\w.+-]+)/iu.exec(request)
    if (release) tag = uniqueTarget(tag, release[1])
    if (merge || dispatch || release) {
      for (const name of [location?.[1], merge?.[1]]) {
        uniqueTarget(repository?.toLowerCase(), name?.toLowerCase())
        repository ??= name
      }
    }
  }
  const github = repository
    ? (TaskEvidence.shape.github.safeParse({ ...declared, repository, pullNumber: pull, workflow, branch, tag }).data ??
      rejectTargets())
    : undefined
  return { files, commands, pull, workflow, tag, branch, github }
}

function withdrawsFiles(action: string) {
  return /(?:^|[，,]\s*)(?:(?:请)?(?:先)?(?:不要|别|不许|无需)(?:再)?(?:写入|写文件|写入文件|生成文件|创建文件|修改文件|覆盖文件)了?|(?:please )?(?:do not|don't) write files?)$/iu.test(
    action,
  )
}

function outputPath(action: string) {
  const write =
    /^(?:(?:把|将)[^，]{1,40}?)?(?:写入|写到|保存到|保存为|存为|新建|修改|编辑|创建|生成)(?:文件)?\s*/u.exec(action) ??
    /^(?:write|save|edit|create|update)\s+(?:.{1,60}?\s+(?:to|as)\s+)?(?:file\s+)?/iu.exec(action)
  if (!write) return
  const rest = action.slice(write[0].length)
  const path = /^[\x60"'“]([^\x60"'“”]+)[\x60"'”]/u.exec(rest)?.[1] ?? rest.split(/[\s,，、]/u, 1)[0].replace(/\.$/, '')
  if (!path.includes('://') && /\.[A-Za-z][A-Za-z0-9]{0,11}$/.test(path)) return path
}

function fileReceipt(name: string, input: unknown, output: unknown) {
  if (name === 'read_file') return z.object({ path: z.string() }).safeParse(input).data?.path
  if (name === 'write_file') return z.object({ written: z.string() }).safeParse(output).data?.written
  if (name === 'edit_file') return z.object({ edited: z.string() }).safeParse(output).data?.edited
}

function fileCheck(file: string, workspace: Workspace, startedAt: number) {
  const target = workspace.locate(file)
  const before = libraryStamp()
  let isWritten = false
  let hasCommand = false
  let isReadBack = false

  function libraryStamp() {
    try {
      const stat = fs.statSync(workspace.resolve(target), { bigint: true, throwIfNoEntry: false })
      return stat?.isFile() ? stat.mtimeNs : undefined
    } catch {
      return undefined
    }
  }

  function record(name: string, path?: string) {
    if (name === 'run_command' || name === 'run_coding_agent' || name.includes('__')) hasCommand = true
    if (!path || relative(path, target)) return
    if (name === 'read_file') isReadBack = hasCommand
    else isWritten = true
  }

  function isDelivered() {
    if (!isWritten) {
      if (!hasCommand) return false
      const after = libraryStamp()
      if (after !== undefined) return after !== before
      if (!isReadBack) return false
    }
    try {
      const stat = fs.statSync(target, { throwIfNoEntry: false })
      return Boolean(
        stat?.isFile() && (isWritten || (stat.mtimeMs >= startedAt && Math.floor(stat.mtimeMs) <= Date.now())),
      )
    } catch {
      return false
    }
  }

  return { file, record, isDelivered }
}

function verificationNote(evidence: TaskEvidence, remote?: string) {
  return [
    '\n本次交付核对项（仅核实结果，不代表额外授权）' + JSON.stringify(evidence),
    evidence.files &&
      '文件要写到指定路径。用命令、编程 Agent 或 MCP 生成资料库外的文件后，在已有权限内用 read_file 读回目标文件核实。',
    remote,
    '只核实本次工作，已执行或结果不明的外部操作不要重做。核实不了请说明原因。',
  ]
    .filter(Boolean)
    .join('\n')
}
