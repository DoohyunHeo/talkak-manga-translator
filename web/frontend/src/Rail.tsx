import { useState } from 'react'
import type { Job } from './api'
import { useApp } from './App'
import { AlertIcon, CheckIcon, CloseIcon, Lettering, PauseIcon, PlusIcon } from './icons'
import { jobLine, jobShort, typesetPercent } from './jobText'

/** 왼쪽 먹 기둥 — 세로 제호, 책장·설정, 지금 작업, 새 책. 좁은 창에서는 위쪽 한 줄로 눕는다.
    job은 보여 줄 작업(그 책 화면이거나 닫은 알림이면 null). */
export function Rail(props: { route: string[]; job: Job | null; onDismiss: () => void; guided?: boolean }) {
  const { route, job, onDismiss, guided } = props
  const { system, work, pickAndOpen } = useApp()
  const waiting = work.queue.length
  const [picking, setPicking] = useState(false)
  const onShelf = !route[0] || route[0] === 'new'

  const newBook = async () => {
    if (picking) return
    setPicking(true)
    await pickAndOpen()
    setPicking(false)
  }

  return (
    <header className="rail">
      <a className="rail-brand" href="#/" aria-label="딸깍 — 책장으로">
        <Lettering vertical className="lettering tall" />
        <Lettering className="lettering wide" />
        <span className="roman" translate="no" aria-hidden="true">
          <b>talk</b>ak
        </span>
      </a>
      <nav className="rail-nav" aria-label="화면" hidden={guided}>
        <a href="#/" aria-current={onShelf ? 'page' : undefined}>
          책장
        </a>
        <a href="#/settings" aria-current={route[0] === 'settings' ? 'page' : undefined}>
          설정
        </a>
      </nav>
      <span className="spacer" />
      {system && !guided && (!system.translation_found || system.translation_login === false) && (
        <a className="rail-warn" href="#/settings/translate">
          <AlertIcon size={16} />
          <span>번역 AI 연결 필요</span>
        </a>
      )}
      {work.paused && !guided && (
        <a className="rail-warn" href="#/" title={work.paused}>
          <PauseIcon size={16} />
          <span className="num">대기열 멈춤 {waiting}권</span>
        </a>
      )}
      {job && <RailJob job={job} waiting={work.paused ? 0 : waiting} onDismiss={onDismiss} />}
      {!onShelf && !guided && (
        <button className="rail-new" onClick={newBook} aria-disabled={picking} aria-label="새 책 추가">
          {picking ? <span className="spinner" aria-hidden="true" /> : <PlusIcon size={22} />}
          <span className="label">새 책</span>
        </button>
      )}
    </header>
  )
}

/** 지금 작업 — 누르면 그 책으로. 끝난 작업은 닫을 수 있다. */
function RailJob({ job, waiting, onDismiss }: { job: Job; waiting: number; onDismiss: () => void }) {
  const running = job.status === 'running'
  const percent = typesetPercent(job)
  const tone = running ? 'running' : job.status === 'done' ? 'done' : job.status === 'error' ? 'error' : 'warning'
  const short = percent !== null ? `${job.pages_done} / ${job.pages_total}쪽` : jobShort(job)
  return (
    <div className={`rail-job ${tone}`}>
      {/* 쪽마다 바뀌는 숫자는 읽어 주지 않고, 끝났을 때만 한 번 알린다 */}
      <span className="sr-only" role="status">
        {running ? '' : `‘${job.title}’ ${jobLine(job)}`}
      </span>
      <a className="rail-job-link" href={`#/book/${job.book_id}`} title={`‘${job.title}’ ${jobLine(job, waiting)}`}>
        <span className="rail-job-mark" aria-hidden="true">
          {running ? (
            percent !== null ? (
              <span className="rail-bar">
                <span style={{ transform: `scaleX(${percent / 100})` }} />
              </span>
            ) : (
              <span className="spinner" />
            )
          ) : tone === 'done' ? (
            <CheckIcon size={18} />
          ) : (
            <AlertIcon size={18} />
          )}
        </span>
        <b>{job.title}</b>
        <span className="num">{short}</span>
      </a>
      {!running && (
        <button className="rail-job-close" aria-label="작업 알림 닫기" onClick={onDismiss}>
          <CloseIcon size={14} />
        </button>
      )}
    </div>
  )
}
