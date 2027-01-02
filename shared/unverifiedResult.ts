import type { TaskResult, TaskStatus } from './bridge'
import { harness as english } from './strings/en/harness'
import { harness as chinese } from './strings/zh/harness'

export function isUnverifiedResult(result: Pick<TaskResult, 'status' | 'text' | 'unverifiedSeq'>) {
  return result.status === 'failed' && (result.unverifiedSeq !== undefined || isUnverifiedReason(result.text))
}

const templates = [chinese, english].map(({ tasks }) => tasks.unverified('\0').split('\0'))

export function isUnverifiedTask(task: { status: TaskStatus; failureReason?: string; unverifiedSeq?: number }) {
  return task.status === 'failed' && (task.unverifiedSeq !== undefined || isUnverifiedReason(task.failureReason ?? ''))
}

export function isLegacyCommandReason(reason: string) {
  return [chinese, english].some(({ tasks }) => reason === tasks.unverified('run_command'))
}

function isUnverifiedReason(reason: string) {
  return templates.some(([start, end]) => reason.startsWith(start) && reason.split('\n', 1)[0].endsWith(end))
}
