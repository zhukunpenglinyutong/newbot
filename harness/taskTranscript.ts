import type { TaskResult } from '../shared/bridge'
import { isUnverifiedResult } from '../shared/unverifiedResult'
import type { RunModel } from './runModel'
import type { taskEvidence } from './taskEvidence'
import { strings } from '../shared/strings'
import { clip } from './textWindow'
import type { Store } from './store'
import type { Task } from './types'

export function taskInstruction(store: Store, taskId: string): string | undefined {
  const [first] = store.range(taskId, 1, 1)
  return first?.kind === 'from-bot' ? first.text : undefined
}

export function taskConclusionText(store: Store, task: Task): string | undefined {
  if (task.status !== 'done') return
  const last = store.lastEntry(task.id)
  return last?.kind === 'bot' ? last.text : undefined
}

export function resultText(taskId: string, conclusion: { seq: number; text: string }, maxChars: number) {
  const { text, seq } = conclusion
  if (text.length <= maxChars) return { text }
  const ref = `${taskId}#${seq}`
  return {
    text: `${clip(text, maxChars)}…${strings().harness.tasks.resultClipped(text.length, ref)}`,
    isClipped: true as const,
  }
}

export function chatConclusion(store: Store, botId: string, result: TaskResult) {
  const task = store.task(result.taskId)
  if (!task || task.id !== result.taskId || task.requestedBy !== botId || task.status !== result.status) return
  if (
    result.status === 'failed' &&
    (!isUnverifiedResult(result) || task.failureReason !== result.text || task.unverifiedSeq !== result.unverifiedSeq)
  )
    return
  const last = store.lastEntry(task.id)
  if (last?.kind !== 'bot' || (result.unverifiedSeq !== undefined && result.unverifiedSeq !== last.seq)) return
  return last
}

export type Conclusion = Pick<TaskResult, 'text' | 'isClipped' | 'isUnchanged' | 'unverifiedSeq'>

export function unverifiedResult(
  evidence: ReturnType<typeof taskEvidence>,
  closing?: { seq: number; text: string },
): Conclusion | undefined {
  const missing = evidence.missing(closing?.text)
  if (!missing) return
  const words = strings().harness.tasks
  const failure = missing === 'run_command' && evidence.commandFailure()
  const reason = words.unverified(missing)
  return {
    text: failure ? reason + '\n' + words.commandFailure(failure) : reason,
    ...(closing && { unverifiedSeq: closing.seq }),
  }
}

export function saveTaskResult(
  store: Store,
  task: Task,
  status: 'done' | 'failed' | 'interrupted',
  conclusion: Conclusion,
  run: RunModel | null,
) {
  const failureReason = status === 'failed' ? conclusion.text : undefined
  const result: TaskResult | undefined = store.get().bots[task.requestedBy]
    ? {
        kind: 'task-result',
        isRoutine: task.source.kind === 'routine',
        ...(task.source.kind === 'routine' && { routineId: task.source.routineId }),
        taskId: task.id,
        title: task.title,
        status: status === 'interrupted' ? 'failed' : status,
        ...conclusion,
        flowId: task.flowId,
        model: run?.name(),
        fallbackFrom: run?.fallbackFrom(),
      }
    : undefined
  store.saveTask(
    { ...task, status, endedAt: Date.now(), failureReason, unverifiedSeq: conclusion.unverifiedSeq },
    result,
  )
  return result
}
