import { useState, type FormEvent } from 'react'
import { ApiError, post, type Book, type Job } from '../api'
import { useApp } from '../App'
import { go, useDocumentTitle } from '../hooks'
import { FolderIcon, PlusIcon } from '../icons'
import { bookProgress, Cover, statusLine } from '../bookStatus'

export function Home({ manual }: { manual: boolean }) {
  const { books, booksLoaded, job, pickAndOpen, openFolder, refreshBooks, toast } = useApp()
  const [typing, setTyping] = useState(manual)
  const [path, setPath] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [found, setFound] = useState<Book[] | null>(null) // 상위 폴더에서 찾은 책들
  useDocumentTitle(books.length ? '책장' : '')

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!path.trim()) {
      setError('원고 폴더 경로를 적으세요.')
      return
    }
    setBusy(true)
    try {
      await openFolder(path.trim())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const pick = async () => {
    setBusy(true)
    await pickAndOpen()
    setBusy(false)
  }

  // 상위 폴더 하나 → 그림이 든 하위 폴더마다 책 한 권 (책장에 바로 넣는다)
  const addMany = async (parent: string) => {
    const result = await post<{ books: Book[] }>('/api/books/batch', { parent_dir: parent })
    setFound(result.books)
    await refreshBooks()
  }

  const pickMany = async () => {
    if (busy) return
    setBusy(true)
    try {
      const picked = await post<{ path: string | null }>('/api/dialog/folder', {})
      if (picked.path) await addMany(picked.path)
    } catch (e) {
      if (e instanceof ApiError && e.status === 501) setTyping(true) // 폴더 고르기 창을 못 띄우면 경로를 적게
      toast((e as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const typedMany = async () => {
    if (busy) return
    if (!path.trim()) {
      setError('여러 권이 든 폴더의 경로를 적으세요.')
      return
    }
    setBusy(true)
    try {
      await addMany(path.trim())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  // 책 목록을 받기 전에는 그리지 않는다 — 첫 방문 인사말이 잠깐 떴다가 바뀌지 않게 (받는 데 보통 0.1초 안)
  if (!booksLoaded) return null

  const typeLink = !typing && (
    <button className="link" onClick={() => setTyping(true)}>
      경로를 직접 적기
    </button>
  )
  const pathForm = typing && (
    <form onSubmit={submit} className="field path-form">
      <label htmlFor="folder-path">원고 폴더 경로</label>
      <div className="row">
        <input
          id="folder-path"
          name="folder-path"
          className="input"
          value={path}
          onChange={(e) => {
            setPath(e.target.value)
            setError('')
          }}
          placeholder="D:\만화\예시 만화 03권…"
          autoComplete="off"
          spellCheck={false}
          autoFocus
        />
        <button className="btn" type="submit" aria-disabled={busy}>
          열기
        </button>
        <button className="btn" type="button" onClick={typedMany} aria-disabled={busy}>
          안의 폴더를 한 권씩
        </button>
      </div>
      {error && (
        <span className="error-text" role="alert">
          {error}
        </span>
      )}
    </form>
  )
  const foundPanel = found && <FoundBooks found={found} job={job} onClose={() => setFound(null)} />

  // 처음: 안내와 단추, 그 아래 아직 아무것도 없는 책장 (안 끝난 쪽처럼 파란 안내선만)
  if (!books.length) {
    return (
      <>
        <section className="welcome" aria-labelledby="welcome-title">
          <h1 id="welcome-title">만화 폴더를 고르면 번역을 시작합니다</h1>
          <p>
            쪽 그림(jpg, png, webp)이 든 폴더를 고르세요. 번역한 쪽은 그 폴더 옆 ‘폴더 이름_번역’ 폴더에 같은 파일
            이름으로 저장됩니다. 여러 권이면 그 폴더들이 든 폴더를 ‘여러 권 한꺼번에’로 고르면 한 권씩 차례로 번역합니다.
          </p>
          <div className="row">
            <button className="btn primary" onClick={pick} aria-disabled={busy}>
              {busy ? <span className="spinner" aria-hidden="true" /> : <FolderIcon />}
              폴더 고르기
            </button>
            <button className="btn" onClick={pickMany} aria-disabled={busy}>
              <FolderIcon />
              여러 권 한꺼번에…
            </button>
            {typeLink}
          </div>
          {pathForm}
        </section>
        {foundPanel}
        <div className="blank-shelf" aria-hidden="true">
          {[0, 1, 2, 3, 4, 5].map((slot) => (
            <div key={slot} className="slot" />
          ))}
        </div>
      </>
    )
  }

  return (
    <>
      <header className="shelf-head">
        <div className="titles">
          <h1 className="page-title">책장</h1>
          <p className="num">책 {books.length}권</p>
        </div>
        <div className="actions">
          {typeLink}
          <button className="btn" onClick={pickMany} aria-disabled={busy}>
            <FolderIcon />
            여러 권 한꺼번에…
          </button>
          <button className="btn primary" onClick={pick} aria-disabled={busy}>
            {busy ? <span className="spinner" aria-hidden="true" /> : <PlusIcon />}
            새 책 번역하기
          </button>
        </div>
      </header>
      {pathForm}
      {foundPanel}
      <section aria-label="책 목록">
        <div className="shelf">
          {books.map((book) => {
            const line = statusLine(book, job)
            const progress = bookProgress(book, job)
            return (
              <a key={book.id} className="shelf-item" href={`#/book/${book.id}`}>
                <div className="sheet">
                  <Cover book={book} width={320} />
                  {progress !== null && (
                    <span className="cover-bar" aria-hidden="true">
                      <span style={{ width: `${Math.round(progress * 100)}%` }} />
                    </span>
                  )}
                </div>
                <b>{book.title}</b>
                <span className={`num ${line.tone}`}>{line.text}</span>
              </a>
            )
          })}
        </div>
      </section>
    </>
  )
}

/** 상위 폴더에서 찾은 책들 — 끝나지 않은 책을 한 번에 차례로 세운다. */
function FoundBooks({ found, job, onClose }: { found: Book[]; job: Job | null; onClose: () => void }) {
  const { toast } = useApp()
  const [queueing, setQueueing] = useState(false)
  const todo = found.filter((book) => book.status !== 'done' && book.status !== 'missing')
  const finished = found.filter((book) => book.status === 'done').length
  const running = job?.status === 'running'

  const queueAll = async () => {
    if (queueing) return
    setQueueing(true)
    try {
      const result = await post<{ added: number; job: Job | null }>('/api/queue', {
        book_ids: todo.map((book) => book.id),
        mode: 'resume',
      })
      toast(running ? `${result.added}권을 차례에 넣었습니다.` : `${result.added}권을 차례로 번역합니다.`)
      onClose()
      if (result.job?.status === 'running') go(`book/${result.job.book_id}`)
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setQueueing(false)
    }
  }

  return (
    <section className="panel found" aria-labelledby="found-title">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        <h2 id="found-title">책 {found.length}권을 찾았습니다</h2>
        <p className="lead">
          폴더마다 옆에 ‘폴더 이름_번역’ 폴더를 따로 만들어 저장합니다. 찾은 책은 책장에도 넣어 두었습니다.
          {finished > 0 && ` 번역을 끝낸 ${finished}권은 빼고 차례에 넣습니다.`}
        </p>
      </div>
      <ol className="found-list">
        {found.map((book) => (
          <li key={book.id}>
            <a href={`#/book/${book.id}`}>{book.title}</a>
            <span className="num">{statusLine(book, job).text}</span>
          </li>
        ))}
      </ol>
      <div className="row">
        {todo.length > 0 ? (
          <button className="btn primary" onClick={queueAll} aria-disabled={queueing}>
            {queueing && <span className="spinner" aria-hidden="true" />}
            {running ? `${todo.length}권을 차례에 넣기` : `${todo.length}권 차례로 번역 시작`}
          </button>
        ) : (
          <span style={{ color: 'var(--tone)' }}>모두 번역을 끝낸 책입니다.</span>
        )}
        <button className="btn" onClick={onClose}>
          닫기
        </button>
      </div>
    </section>
  )
}
