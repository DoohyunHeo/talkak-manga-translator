import { useState } from 'react'
import type { Job } from './api'
import { useApp } from './App'
import { AlertIcon, BrandMark, CheckIcon, CloseIcon, PlusIcon, SettingsIcon, ShelfIcon } from './icons'
import { jobLine, jobShort, typesetPercent } from './jobText'

/** 위쪽 한 줄 — 제품 표시, 책장·설정, 지금 작업, 새 책. job은 보여 줄 작업(그 책 화면이거나 닫은 알림이면 null). */
export function TopBar(props: { route: string[]; job: Job | null; onDismiss: () => void; guided?: boolean }) {
  const { route, job, onDismiss, guided } = props
  const { system, pickAndOpen } = useApp()
  const [picking, setPicking] = useState(false)
  const onShelf = !route[0] || route[0] === 'new'

  const newBook = async () => {
    if (picking) return
    setPicking(true)
    await pickAndOpen()
    setPicking(false)
  }

  return (
    <header className="appbar">
      <a className="brand" href="#/">
        <BrandMark />
        <span className="wordmark">TALKAK</span>
      </a>
      <nav className="appnav" aria-label="화면" hidden={guided}>
        <a href="#/" aria-current={onShelf ? 'page' : undefined}>
          <ShelfIcon />
          책장
        </a>
        <a href="#/settings" aria-current={route[0] === 'settings' ? 'page' : undefined}>
          <SettingsIcon />
          설정
        </a>
      </nav>
      <span className="spacer" />
      {system && !system.translation_found && (
        <a className="appbar-warn" href="#/settings">
          <AlertIcon size={16} />
          번역 연결 필요
        </a>
      )}
      {job && <JobChip job={job} onDismiss={onDismiss} />}
      {!onShelf && !guided && (
        <button className="btn new-book" onClick={newBook} aria-disabled={picking} aria-label="새 책 번역하기">
          {picking ? <span className="spinner" aria-hidden="true" /> : <PlusIcon />}
          <span className="label">새 책</span>
        </button>
      )}
    </header>
  )
}

/** 지금 작업 — 누르면 그 책으로. 끝난 작업은 닫을 수 있다. */
function JobChip({ job, onDismiss }: { job: Job; onDismiss: () => void }) {
  const running = job.status === 'running'
  const percent = typesetPercent(job)
  const tone = running ? 'running' : job.status === 'done' ? 'done' : job.status === 'error' ? 'error' : 'warning'
  return (
    <div className={`job-chip ${tone}`}>
      {/* 쪽마다 바뀌는 숫자는 읽어 주지 않고, 끝났을 때만 한 번 알린다 */}
      <span className="sr-only" role="status">
        {running ? '' : `‘${job.title}’ ${jobLine(job)}`}
      </span>
      <a className="job-link" href={`#/book/${job.book_id}`} title={jobLine(job)}>
        <span className="job-mark" aria-hidden="true">
          {running ? (
            percent !== null ? <Ring percent={percent} /> : <span className="spinner" />
          ) : tone === 'done' ? (
            <CheckIcon size={16} />
          ) : (
            <AlertIcon size={16} />
          )}
        </span>
        <span className="job-text">
          <b>{job.title}</b>
          <span className="num">{jobShort(job)}</span>
        </span>
      </a>
      {!running && (
        <button className="btn ghost small icon" aria-label="작업 알림 닫기" onClick={onDismiss}>
          <CloseIcon size={16} />
        </button>
      )}
    </div>
  )
}

/** 쓰기 진행 고리 — 파란 연필로 채운다. */
function Ring({ percent }: { percent: number }) {
  const r = 7
  const length = 2 * Math.PI * r
  return (
    <svg width="18" height="18" viewBox="0 0 18 18">
      <circle cx="9" cy="9" r={r} fill="none" strokeWidth="2.5" style={{ stroke: 'var(--sunk)' }} />
      <circle
        cx="9"
        cy="9"
        r={r}
        fill="none"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeDasharray={`${(length * percent) / 100} ${length}`}
        transform="rotate(-90 9 9)"
        style={{ stroke: 'var(--blue)' }}
      />
    </svg>
  )
}
