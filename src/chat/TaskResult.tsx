import { useState } from 'react'
import { strings } from '../../shared/strings'
import { type Loaded, settle } from '../ipcErrorMessage'
import { useTasks } from '../TasksContext'
import { Icon } from '../ui/Icon'
import type { Message } from './chatMessages'
import { Markdown } from './Markdown'

export function TaskResult({ botId, message }: { botId: string; message: Extract<Message, { kind: 'task-result' }> }) {
  const { taskConclusion, reviewRoutineReports } = useTasks()
  const words = strings().chat.messages
  const [isOpen, setIsOpen] = useState(false)
  const [full, setFull] = useState<Loaded<string> | 'loading'>()
  const [review, setReview] = useState<Loaded<void> | 'loading'>()
  async function read() {
    if (message.resultSeq === undefined) return
    setFull('loading')
    setFull(await settle(taskConclusion(botId, message.resultSeq)))
  }
  return (
    <>
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 wrap-anywhere">
        {message.model || message.result ? (
          <button
            type="button"
            aria-expanded={isOpen}
            onClick={() => {
              if (!isOpen && !full) void read()
              setIsOpen(!isOpen)
            }}
            className="group -mx-1 inline-flex max-w-full items-center gap-1 rounded-sm px-1 text-left"
          >
            {message.text}
            <span className="shrink-0 transition-transform duration-150 group-aria-expanded:rotate-90">
              <Icon name="chevron" size={13} />
            </span>
          </button>
        ) : (
          <span>{message.text}</span>
        )}
        <time className="text-xs whitespace-nowrap text-muted tabular-nums">{message.time}</time>
      </div>
      {isOpen && message.result && (
        <div className="mt-2 max-h-80 overflow-y-auto rounded-lg bg-surface px-3 py-2 text-ink shadow-ring">
          {message.isUnverified && <p className="mb-2 whitespace-pre-wrap wrap-anywhere">{message.result}</p>}
          {full === 'loading' ? (
            <div role="status" className="text-xs text-muted">
              {words.readingConclusion}
            </div>
          ) : (
            <>
              {full?.kind === 'failed' && (
                <div role="alert" className="mb-2 text-xs text-soft">
                  {full.message}
                  <button type="button" onClick={read} className="ml-1 rounded-sm px-1 text-ink underline">
                    {words.retryConclusion}
                  </button>
                </div>
              )}
              {message.isUnverified ? (
                full?.kind === 'loaded' && (
                  <>
                    <p className="mb-1 border-t border-line pt-2 text-xs font-semibold text-soft">
                      {words.unverifiedText}
                    </p>
                    <p className="whitespace-pre-wrap wrap-anywhere">{full.value}</p>
                  </>
                )
              ) : (
                <Markdown text={full?.kind === 'loaded' ? full.value : message.result} />
              )}
            </>
          )}
        </div>
      )}
      {isOpen && message.report?.kind === 'kept' && <p className="mt-2 text-xs">{words.reviewKept}</p>}
      {isOpen && message.report?.kind === 'unchanged' && <p className="mt-2 text-xs">{words.unchangedDetail}</p>}
      {isOpen && message.reviewSeqs && reviewRoutineReports && (
        <div className="mt-2 text-xs">
          <button
            type="button"
            disabled={review === 'loading'}
            className="-mx-1 rounded-sm px-1 py-0.5 text-accent"
            onClick={async () => {
              if (!message.reviewSeqs) return
              setReview('loading')
              setReview(await settle(reviewRoutineReports(botId, message.reviewSeqs)))
            }}
          >
            {review === 'loading' ? words.reviewing : words.reviewReports(message.reviewSeqs.length)}
          </button>
          {review !== 'loading' && review?.kind === 'failed' && <p role="alert">{review.message}</p>}
        </div>
      )}
      {isOpen && message.model && <div className="mt-1 text-xs wrap-anywhere">{words.taskModel(message.model)}</div>}
    </>
  )
}
