import { useCallback, useEffect, useRef, useState } from 'react'
import { api, post, type OldLibrary, type OldProgram } from './api'
import { useApp } from './App'
import { ConfirmDialog, Modal } from './ConfirmDialog'
import { failedLine, PickFolderDialog } from './FolderDialogs'
import { AlertIcon, FolderIcon } from './icons'
import { Prose } from './Prose'

const POLL_MS = 600
const LATER_KEY = 'shelf.moveLater' // ‘나중에’를 골랐는지 — 그 뒤로는 창 대신 한 줄로만 알린다

const readLater = () => {
  try {
    return localStorage.getItem(LATER_KEY) === '1'
  } catch {
    return false
  }
}

const sizeText = (bytes: number) => (bytes >= 1e9 ? `${(bytes / 1024 ** 3).toFixed(1)}GB` : `${Math.max(1, Math.round(bytes / 1024 ** 2))}MB`)

/** 아직 책장으로 옮기지 않은 예전 방식의 책 — 옮기는 동안에는 끝날 때까지 지켜본다. */
export function useOldLibrary() {
  const { refreshBooks, toast } = useApp()
  const [status, setStatus] = useState<OldLibrary | null>(null)
  const read = useCallback(() => api<OldLibrary>('/api/old-library').then(setStatus, () => {}), [])
  useEffect(() => {
    read()
  }, [read])
  const moving = !!status?.moving
  const total = useRef(0)
  if (status?.moving) total.current = status.moving.total
  useEffect(() => {
    if (!moving) return
    const timer = window.setInterval(read, POLL_MS)
    return () => {
      window.clearInterval(timer)
      refreshBooks()
    }
  }, [moving, read, refreshBooks])
  // 다 옮겼으면 몇 권을 옮겼는지 알린다
  const was = useRef(false)
  useEffect(() => {
    if (was.current && !moving && status) {
      const moved = total.current - status.failed.length
      if (moved > 0) toast(`${moved}권을 책장으로 옮겼습니다.`)
    }
    was.current = moving
  }, [moving, status, toast])
  return { status, setStatus }
}

/** 예전 방식의 책을 책장으로 옮기라는 안내 — 처음에는 창으로 묻고, ‘나중에’를 고르면 한 줄로 남긴다. */
export function MoveOldBooks({ status, onStatus }: { status: OldLibrary | null; onStatus: (status: OldLibrary) => void }) {
  const { fail } = useApp()
  const [later, setLater] = useState(readLater)
  const [asking, setAsking] = useState(true)
  if (!status || (!status.books && !status.moving)) return null

  if (status.moving) {
    const { done, total, title } = status.moving
    return (
      <div className="moving-old" role="group" aria-label="번역본을 책장으로 옮기는 중">
        <b className="num">
          번역본을 책장으로 옮기는 중입니다. {done} / {total}권
        </b>
        <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done} aria-label="옮긴 책 수">
          <span style={{ transform: `scaleX(${done / total})` }} />
        </div>
        <span>
          <Prose>{`지금 옮기는 책: ${title}. 다 옮길 때까지는 번역을 시작할 수 없습니다. 도중에 딸깍이 꺼져도 다음에 이어서 옮길 수 있습니다.`}</Prose>
        </span>
      </div>
    )
  }

  const move = async () => {
    setAsking(false)
    try {
      onStatus(await post<OldLibrary>('/api/old-library/move'))
    } catch (e) {
      fail(e)
    }
  }
  const postpone = () => {
    setLater(true)
    setAsking(false)
    try {
      localStorage.setItem(LATER_KEY, '1')
    } catch {
      // 적어 두지 못하면 다음에 켤 때 한 번 더 묻는다
    }
  }
  const failed = status.failed.length > 0
  return (
    <>
      <div className={`notice ${failed ? 'warning' : 'info'}`} role="status">
        {failed ? <AlertIcon /> : <FolderIcon />}
        <span className="grow">
          <Prose>
            {failed
              ? `책장으로 옮기지 못한 책이 있습니다. ${failedLine(status.failed, '옮기지')}`
              : `전에 번역한 책 ${status.books}권이 아직 원본 폴더 옆에 있습니다. 책장으로 옮기면 한곳에 모아 관리할 수 있습니다.`}
          </Prose>
        </span>
        <button className="btn small" onClick={failed ? move : () => { setLater(false); setAsking(true) }}>
          {failed ? '다시 옮기기' : '책장으로 옮기기…'}
        </button>
      </div>
      {asking && !later && !failed && (
        <ConfirmDialog
          title={status.resumed ? `옮기다 멈춘 번역본 ${status.books}권을 마저 옮길까요?` : `전에 번역한 책 ${status.books}권을 책장으로 옮길까요?`}
          body={`원본 폴더 옆에 있는 번역본 ${sizeText(status.bytes)}를 딸깍 폴더 안의 ‘책장’ 폴더로 옮깁니다. 원본 그림은 옮기지 않고 그대로 둡니다. 옮기는 동안에는 번역할 수 없습니다. 지금 옮기지 않아도 책을 읽고 번역할 수 있습니다.`}
          cancelLabel="나중에"
          confirmLabel="옮기기"
          onCancel={postpone}
          onConfirm={move}
        />
      )}
    </>
  )
}

/** 이전 딸깍 폴더에서 책과 사전, 설정 가져오기 — 폴더를 고르면 무엇이 있는지 보여 준 뒤에 가져온다. */
export function CarryDialog({ onCancel, onStarted }: { onCancel: () => void; onStarted: (status: OldLibrary) => void }) {
  const { refreshBooks, refreshSystem, toast } = useApp()
  const [found, setFound] = useState<OldProgram | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const goRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    goRef.current?.focus()
  }, [found])

  if (!found) {
    return (
      <PickFolderDialog
        title="이전 딸깍 폴더에서 가져오기"
        pickTitle="이전 딸깍 폴더 고르기"
        onCancel={onCancel}
        onPicked={async ([path]) => setFound(await post<OldProgram>('/api/old-library/look', { path }))}
      >
        <p>
          <Prose>전에 쓰던 딸깍 폴더를 고르세요. launch.bat이 들어 있는 폴더입니다. 책과 사전, 설정을 이 딸깍으로 가져옵니다.</Prose>
        </p>
      </PickFolderDialog>
    )
  }
  const carry = async () => {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      const status = await post<OldLibrary>('/api/old-library/carry', { path: found.path })
      await Promise.all([refreshBooks(), refreshSystem()])
      if (!found.books) toast('사전과 설정을 가져왔습니다.')
      onStarted(status)
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }
  const what = [
    found.books && `책 ${found.books}권 (번역본 ${sizeText(found.bytes)})`,
    found.terms && `사전 항목 ${found.terms}개`,
    found.settings && '설정과 글꼴',
  ].filter(Boolean)
  return (
    <Modal labelledBy="carry-title" onCancel={() => !busy && onCancel()}>
      <h2 id="carry-title">이 딸깍으로 가져올까요?</h2>
      <ul className="missing-folders num">
        {what.map((line) => (
          <li key={String(line)}>{line}</li>
        ))}
      </ul>
      <p>
        <Prose>
          {found.books
            ? '번역본은 이 딸깍의 책장으로 옮겨 오고, 원본 그림은 그대로 둡니다. 이전 딸깍이 켜져 있으면 먼저 끄세요.'
            : '이전 딸깍의 파일은 그대로 남습니다.'}
        </Prose>
      </p>
      {error && (
        <span className="error-text" role="alert">
          {error}
        </span>
      )}
      <div className="row">
        <button className="btn" onClick={onCancel} disabled={busy}>
          취소
        </button>
        <button className="btn primary" ref={goRef} onClick={carry} disabled={busy}>
          {busy && <span className="spinner" aria-hidden="true" />}
          가져오기
        </button>
      </div>
    </Modal>
  )
}
