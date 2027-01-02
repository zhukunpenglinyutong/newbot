import { isUnfinished, type TaskView } from '../shared/bridge'
import { strings } from '../shared/strings'
import type { Store } from './store'
import type { Task } from './types'

export const RECENT_TASKS = 20

export function taskViews(store: Store, botId: string): TaskView[] {
  const recent = store.tasksOf(botId, RECENT_TASKS)
  if (recent.length < RECENT_TASKS || !recent.every(isUnfinished)) return recent.map(taskView)
  return recent.concat(store.olderUnfinished(botId, RECENT_TASKS)).map(taskView)
}

export function taskView(task: Task): TaskView {
  return {
    id: task.id,
    title: task.title,
    status: task.status,
    isStopRequested: task.isStopRequested,
    statusText: task.isStopRequested && task.status === 'running' ? strings().task.now.stopping : task.statusText,
    createdAt: task.createdAt,
    startedAt: task.startedAt,
    deadline: task.deadline,
    heardAt: task.heardAt,
    agent: task.agent,
    continues: task.continues,
    endedAt: task.endedAt ?? null,
    requestedBy: task.requestedBy === task.botId ? null : task.requestedBy,
    isRoutine: task.source.kind === 'routine',
    flowId: task.flowId,
    miniAppId: task.miniAppId,
    model: task.model?.model,
    failureReason: task.failureReason,
    unverifiedSeq: task.unverifiedSeq,
    amendments: task.amendments,
  }
}
