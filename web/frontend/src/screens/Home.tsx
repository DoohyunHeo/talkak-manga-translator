import { useRef, useState, type FormEvent } from 'react'
import { Prose } from '../Prose'
import { ApiError, post, type Book } from '../api'
import { useApp } from '../App'
import { go, useDocumentTitle } from '../hooks'
import { FolderIcon, PlusIcon } from '../icons'
import { NewFolderDialog } from '../FolderDialogs'
import { FolderTile, groupFolders } from '../folders'
import { QueuePanel } from '../QueuePanel'

export function Home({ manual }: { manual: boolean }) {
  const { books, shelfFolders, booksLoaded, work, pickAndOpen, openFolder, refreshBooks, toast } = useApp()
  const [typing, setTyping] = useState(manual)
  const [path, setPath] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const importing = useRef(false)
  const [naming, setNaming] = useState(false)
  useDocumentTitle(books.length || shelfFolders.length ? '책장' : '')

  const runImport = async (action: () => Promise<void>, onError: (error: unknown) => void) => {
    if (importing.current) return
    importing.current = true
    setBusy(true)
    try {
      await action()
    } catch (e) {
      onError(e)
    } finally {
      importing.current = false
      setBusy(false)
    }
  }

  const showImportError = (e: unknown) => setError((e as Error).message)
  const toastImportError = (e: unknown) => toast((e as Error).message, 'error')
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (importing.current) return
    const folder = path.trim()
    if (!folder) {
      setError('원고 폴더 경로를 입력하세요.')
      return
    }
    return runImport(() => openFolder(folder), showImportError)
  }

  const pick = () => runImport(pickAndOpen, toastImportError)

  // 상위 폴더 하나 → 그림이 든 하위 폴더마다 책 한 권. 책장에 넣고 그 폴더를 연다 (한 권뿐이면 그 책)
  const addMany = async (parent: string) => {
    const result = await post<{ books: Book[] }>('/api/books/batch', { parent_dir: parent })
    await refreshBooks()
    if (result.books.length === 1) go(`book/${result.books[0].id}`)
    else if (result.books.length) go(`folder/${result.books[0].folder_id}`)
  }

  const pickMany = () => runImport(async () => {
    const picked = await post<{ path: string | null }>('/api/dialog/folder', {})
    if (picked.path) await addMany(picked.path)
  }, (e) => {
    if (e instanceof ApiError && e.status === 501) setTyping(true) // 폴더 고르기 창을 못 띄우면 경로를 적게
    toastImportError(e)
  })

  const typedMany = () => {
    if (importing.current) return
    const folder = path.trim()
    if (!folder) {
      setError('여러 권이 든 폴더의 경로를 입력하세요.')
      return
    }
    return runImport(() => addMany(folder), showImportError)
  }

  // 책 목록을 받기 전에는 그리지 않는다 — 첫 방문 인사말이 잠깐 떴다가 바뀌지 않게 (받는 데 보통 0.1초 안)
  if (!booksLoaded) return null
  // 책장은 책을 폴더로 묶어 보인다 — 폴더는 원고 폴더가 놓인 실제 폴더이고, 책장에서 새로 만들 수도 있다
  const folders = groupFolders(books, shelfFolders)

  const typeLink = !typing && (
    <button className="link" onClick={() => setTyping(true)}>
      경로 직접 입력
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
        <button className="btn" type="submit" disabled={busy}>
          열기
        </button>
        <button className="btn" type="button" onClick={typedMany} disabled={busy}>
          하위 폴더를 한 권씩
        </button>
      </div>
      {error && (
        <span className="error-text" role="alert">
          {error}
        </span>
      )}
    </form>
  )

  // 처음: 안내와 단추, 그 아래 아직 아무것도 없는 책장 (점선 안에 옅은 망점만)
  if (!folders.length) {
    return (
      <>
        <section className="welcome" aria-labelledby="welcome-title">
          <h1 id="welcome-title">번역할 만화 폴더를 고르세요</h1>
          <p><Prose>
            만화 그림 파일(jpg, png, webp)이 든 폴더를 고르세요. 압축 파일(zip, cbz)은 먼저 압축을 풀어야 합니다. 책장에 추가되며, ‘번역 시작’을 누르면 번역합니다. 번역본은
            그 폴더 옆의 ‘폴더 이름_번역’ 폴더에 같은 파일 이름으로 저장됩니다. 여러 권을 추가하려면 ‘여러 권 추가’를 눌러
            권별 폴더가 모여 있는 상위 폴더를 고르세요.
          </Prose></p>
          <div className="row">
            <button className="btn primary" onClick={pick} disabled={busy}>
              {busy ? <span className="spinner" aria-hidden="true" /> : <FolderIcon />}
              폴더 고르기
            </button>
            <button className="btn" onClick={pickMany} disabled={busy}>
              <FolderIcon />
              여러 권 추가…
            </button>
            {typeLink}
          </div>
          {pathForm}
        </section>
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
          <p className="num">
            폴더 {folders.length}개, {books.length}권
          </p>
        </div>
        <div className="actions">
          {typeLink}
          <button className="btn" onClick={() => setNaming(true)}>
            새 폴더…
          </button>
          <button className="btn" onClick={pickMany} disabled={busy}>
            <FolderIcon />
            여러 권 추가…
          </button>
          <button className="btn primary" onClick={pick} disabled={busy}>
            {busy ? <span className="spinner" aria-hidden="true" /> : <PlusIcon />}
            새 책 추가
          </button>
        </div>
      </header>
      {pathForm}
      <QueuePanel />
      <section aria-label="폴더 목록">
        <div className="shelf folders">
          {folders.map((folder) => (
            <FolderTile key={folder.id} folder={folder} work={work} />
          ))}
        </div>
      </section>
      {naming && (
        <NewFolderDialog
          onCancel={() => setNaming(false)}
          onCreated={(folder) => {
            // 만든 폴더 안으로 바로 들어간다 — 거기서 책을 가져온다
            setNaming(false)
            go(`folder/${folder.id}`)
          }}
        />
      )}
    </>
  )
}
