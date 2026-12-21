import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ApiError, post, type Book, type ShelfFolder } from './api'
import { useApp } from './App'
import { Modal } from './ConfirmDialog'
import { groupFolders, type Folder } from './folders'
import { FolderIcon } from './icons'
import { Prose } from './Prose'

/** 폴더 이름 길이 한도 — 서버와 같다. */
const FOLDER_NAME_MAX = 60

/** 책을 폴더로 옮긴 결과 — 옮긴 책들과, 못 옮긴 책마다 그 까닭. */
export type Brought = { books: Book[]; failed: { title: string; message: string }[] }

/** 못 옮긴 책을 알리는 한 줄. */
export const failedLine = (failed: Brought['failed']) =>
  failed.length === 1
    ? `‘${failed[0].title}’: ${failed[0].message}`
    : `${failed.length}권을 옮기지 못했습니다. 그중 ‘${failed[0].title}’: ${failed[0].message}`

const parentOf = (dir: string) => dir.replace(/[\\/]+[^\\/]+[\\/]*$/, '')

/** 책장 폴더 만들기 — 만들 위치와 이름을 받아 그 자리에 실제 폴더를 만든다. */
export function NewFolderDialog({ onCancel, onCreated }: { onCancel: () => void; onCreated: (folder: ShelfFolder) => void }) {
  const { books, shelfFolders, refreshBooks } = useApp()
  // 처음 위치는 가장 최근에 쓴 책장 폴더가 놓인 곳
  const [parent, setParent] = useState(() => parentOf(groupFolders(books, shelfFolders)[0]?.dir ?? ''))
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const parentRef = useRef<HTMLInputElement>(null)
  const nameRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    ;(parent ? nameRef : parentRef).current?.focus()
    // 처음 열 때 한 번만 — 위치가 이미 있으면 이름부터 적는다
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const browse = async () => {
    try {
      const chosen = await post<{ path: string | null }>('/api/dialog/folder', {
        title: '폴더를 만들 위치 고르기',
        initial: parent,
        preload: false,
      })
      if (chosen.path) {
        setParent(chosen.path)
        setError('')
        nameRef.current?.focus()
      }
    } catch (e) {
      // 폴더 고르기 창을 못 띄우면 위치를 직접 적는다
      setError(e instanceof ApiError && e.status === 501 ? '폴더 고르기 창을 열 수 없습니다. 위치를 직접 입력하세요.' : (e as Error).message)
      parentRef.current?.focus()
    }
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (busy) return
    if (!parent.trim()) {
      setError('폴더를 만들 위치를 고르세요.')
      parentRef.current?.focus()
      return
    }
    if (!name.trim()) {
      setError('폴더 이름을 입력하세요.')
      nameRef.current?.focus()
      return
    }
    setBusy(true)
    try {
      const folder = await post<ShelfFolder>('/api/folders', { parent_dir: parent.trim(), name: name.trim() })
      await refreshBooks()
      onCreated(folder)
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }

  const where = parent.trim().replace(/[\\/]+$/, '')
  return (
    <Modal labelledBy="new-folder-title" onCancel={onCancel}>
      <h2 id="new-folder-title">새 폴더 만들기</h2>
      <p>
        <Prose>고른 위치에 실제 폴더를 만듭니다. 이 폴더로 가져온 책은 원고 폴더가 이 안으로 옮겨집니다.</Prose>
      </p>
      <form className="field" onSubmit={submit} noValidate>
        <label htmlFor="new-folder-parent">만들 위치</label>
        <div className="pick-path">
          <input
            id="new-folder-parent"
            name="new-folder-parent"
            ref={parentRef}
            className="input"
            value={parent}
            onChange={(e) => {
              setParent(e.target.value)
              setError('')
            }}
            placeholder="D:\만화…"
            autoComplete="off"
            spellCheck={false}
          />
          <button className="btn" type="button" onClick={browse}>
            <FolderIcon />
            찾아보기…
          </button>
        </div>
        <label htmlFor="new-folder-name">폴더 이름</label>
        <input
          id="new-folder-name"
          name="new-folder-name"
          ref={nameRef}
          className="input"
          value={name}
          onChange={(e) => {
            setName(e.target.value)
            setError('')
          }}
          placeholder="작품 이름…"
          maxLength={FOLDER_NAME_MAX}
          autoComplete="off"
          spellCheck={false}
        />
        {where && name.trim() && !error && (
          <span className="made-path">
            만들 폴더: {where}\{name.trim()}
          </span>
        )}
        {error && (
          <span className="error-text" role="alert">
            {error}
          </span>
        )}
        <div className="row">
          <button className="btn" type="button" onClick={onCancel}>
            취소
          </button>
          <button className="btn primary" type="submit" aria-disabled={busy}>
            {busy && <span className="spinner" aria-hidden="true" />}
            만들기
          </button>
        </div>
      </form>
    </Modal>
  )
}

type ImportProps = { folder: Folder; onCancel: () => void; onDone: (result: Brought) => void }

/** 책 가져오기 — 고른 책 폴더가 이 책장 폴더 안으로 옮겨진다고 알린 뒤에 폴더를 고르게 한다.
 * 책 한 권의 폴더든, 책 폴더가 여러 개 든 폴더든 한 번에 가져온다. */
export function ImportDialog({ folder, onCancel, onDone }: ImportProps) {
  const { refreshBooks } = useApp()
  const [typing, setTyping] = useState(false)
  const [path, setPath] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const pickRef = useRef<HTMLButtonElement>(null)
  const pathRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    ;(typing ? pathRef : pickRef).current?.focus()
  }, [typing])

  const bring = async (from: string) => {
    const result = await post<Brought>(`/api/folders/${folder.id}/import`, { path: from })
    await refreshBooks()
    if (result.books.length) onDone(result)
    else setError(failedLine(result.failed))
  }

  const pick = async () => {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      const chosen = await post<{ path: string | null }>('/api/dialog/folder', {
        title: `고른 폴더를 바로 옮깁니다. 옮겨질 곳: ${folder.title}`,
      })
      if (chosen.path) await bring(chosen.path)
    } catch (e) {
      if (e instanceof ApiError && e.status === 501) setTyping(true) // 폴더 고르기 창을 못 띄우면 경로를 적게
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (busy) return
    if (!path.trim()) {
      setError('가져올 폴더의 경로를 입력하세요.')
      return
    }
    setBusy(true)
    setError('')
    try {
      await bring(path.trim())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal labelledBy="import-title" onCancel={onCancel}>
      <h2 id="import-title">책 가져오기</h2>
      <p>
        <Prose>
          {typing ? '입력한 폴더를' : '폴더를 고르면 바로'} ‘{folder.title}’ 폴더 안으로 옮깁니다. 원래 있던 자리에는 남지 않습니다. 이미
          번역한 책은 번역 결과 폴더도 함께 옮깁니다.
        </Prose>
      </p>
      <p>
        <Prose>책 한 권의 폴더를 고르면 그 책을 가져옵니다. 책 폴더가 여러 개 든 폴더를 고르면 그 안의 책을 모두 가져옵니다.</Prose>
      </p>
      <span className="made-path">옮겨질 곳: {folder.dir}</span>
      <form className="field" onSubmit={submit} noValidate>
        {typing && (
          <>
            <label htmlFor="import-path">가져올 폴더 경로</label>
            <input
              id="import-path"
              name="import-path"
              ref={pathRef}
              className="input"
              value={path}
              onChange={(e) => {
                setPath(e.target.value)
                setError('')
              }}
              placeholder="D:\내려받은 만화\예시 만화 03권…"
              autoComplete="off"
              spellCheck={false}
            />
          </>
        )}
        {error && (
          <span className="error-text" role="alert">
            {error}
          </span>
        )}
        <div className="row">
          <button className="btn" type="button" onClick={onCancel}>
            취소
          </button>
          {typing ? (
            <button className="btn primary" type="submit" aria-disabled={busy}>
              {busy && <span className="spinner" aria-hidden="true" />}
              옮겨서 가져오기
            </button>
          ) : (
            <button className="btn primary" type="button" ref={pickRef} onClick={pick} aria-disabled={busy}>
              {busy ? <span className="spinner" aria-hidden="true" /> : <FolderIcon />}
              폴더 골라 옮기기…
            </button>
          )}
        </div>
      </form>
    </Modal>
  )
}

type MoveProps = {
  /** 옮길 책 */
  bookIds: string[]
  /** 지금 든 폴더 — 고를 목록에서 뺀다 */
  fromId: string
  /** 창 제목 */
  title: string
  onCancel: () => void
  onMoved: (folder: Folder, result: Brought) => void
}

/** 책을 옮길 책장 폴더를 고르는 창 — 원고 폴더와 번역 결과 폴더가 그 폴더 안으로 옮겨진다. */
export function MoveDialog({ bookIds, fromId, title, onCancel, onMoved }: MoveProps) {
  const { books, shelfFolders, refreshBooks } = useApp()
  // 창이 떠 있는 동안 목록이 바뀌어도 고르던 줄이 움직이지 않게 처음 목록을 쓴다
  const [others] = useState(() => groupFolders(books, shelfFolders).filter((folder) => folder.id !== fromId))
  const [target, setTarget] = useState(others[0]?.id ?? '')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const listRef = useRef<HTMLDivElement>(null)
  const closeRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    ;(listRef.current?.querySelector<HTMLInputElement>('input:checked') ?? closeRef.current)?.focus()
  }, [])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const folder = others.find((f) => f.id === target)
    if (busy || !folder) return
    setBusy(true)
    setError('')
    try {
      const result = await post<Brought>(`/api/folders/${folder.id}/books`, { book_ids: bookIds })
      await refreshBooks()
      if (result.books.length) onMoved(folder, result)
      else {
        setError(failedLine(result.failed))
        setBusy(false)
      }
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }

  return (
    <Modal labelledBy="move-dialog-title" onCancel={onCancel}>
      <h2 id="move-dialog-title">{title}</h2>
      {others.length ? (
        <>
          <p>
            <Prose>원고 폴더와 번역 결과 폴더를 고른 폴더 안으로 옮깁니다. 지금 있는 자리에는 남지 않습니다.</Prose>
          </p>
          <form className="field" onSubmit={submit} noValidate>
            <div className="folder-pick" role="radiogroup" aria-labelledby="move-dialog-title" ref={listRef}>
              {others.map((folder) => (
                <label key={folder.id}>
                  <input type="radio" name="move-target" checked={target === folder.id} onChange={() => { setTarget(folder.id); setError('') }} />
                  <span className="name">
                    {folder.title}
                    <small>{folder.dir}</small>
                  </span>
                  <span className="num">{folder.books.length ? `${folder.books.length}권` : '빈 폴더'}</span>
                </label>
              ))}
            </div>
            {error && (
              <span className="error-text" role="alert">
                {error}
              </span>
            )}
            <div className="row">
              <button className="btn" type="button" onClick={onCancel}>
                취소
              </button>
              <button className="btn primary" type="submit" aria-disabled={busy}>
                {busy && <span className="spinner" aria-hidden="true" />}
                옮기기
              </button>
            </div>
          </form>
        </>
      ) : (
        <>
          <p>
            <Prose>옮길 다른 폴더가 없습니다. 책장에서 ‘새 폴더’로 폴더를 먼저 만드세요.</Prose>
          </p>
          <div className="row">
            <button className="btn primary" ref={closeRef} onClick={onCancel}>
              닫기
            </button>
          </div>
        </>
      )}
    </Modal>
  )
}
