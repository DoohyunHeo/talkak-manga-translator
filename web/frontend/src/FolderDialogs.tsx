import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { ApiError, downloadExport, post, type Book, type ExportFormat, type Failed, type ShelfFolder } from './api'
import { useApp } from './App'
import { Modal } from './ConfirmDialog'
import { groupFolders, type Folder } from './folders'
import { ArchiveIcon, FolderIcon } from './icons'
import { Prose } from './Prose'

/** 책과 폴더 이름의 길이 한도 — 서버와 같다 (web/library.py). */
const NAME_MAX = 80

/** 넣지 못하거나 옮기지 못한 것(verb = '넣지' · '옮기지')을 알리는 글 — 까닭마다 한 줄에 그 이름을 모두 적는다. */
export function failedLine(failed: Failed, verb: string) {
  const titles = new Map<string, string[]>()
  for (const { title, message } of failed) titles.set(message, [...(titles.get(message) ?? []), `‘${title}’`])
  const lines = [...titles].map(([message, names]) => `${names.join(', ')}: ${message}`)
  return failed.length === 1 ? lines[0] : [`${failed.length}개를 ${verb} 못했습니다.`, ...lines].join('\n')
}

export const NO_PICKER = 501 // 고르기 창을 띄울 수 없는 컴퓨터 (web/server.py)

type PickOptions = { archives?: boolean; several?: boolean; preload?: boolean }

/** Windows의 폴더 고르기 창(archives면 압축 파일 고르기 창) — 고른 것들의 경로 (취소하면 빈 목록). */
export const pickPaths = async (title: string, options: PickOptions) =>
  (await post<{ paths: string[] }>('/api/dialog/folder', { title, ...options })).paths

/** 창 안에서 하는 일 하나 — picking 동안에는 창을 닫을 수 있고(결과는 버린다), changing 동안에는 닫을 수 없다. */
type Phase = 'picking' | 'changing'

function useDialogAction(onCancel: () => void) {
  const active = useRef<object | null>(null)
  const [phase, setPhase] = useState<Phase | null>(null)
  const [error, setError] = useState('')
  useEffect(() => () => { active.current = null }, [])
  const run = async (work: (to: (phase: Phase) => boolean) => Promise<void>, first: Phase = 'changing') => {
    if (active.current) return
    const token = {}
    active.current = token
    const mine = () => active.current === token
    setPhase(first)
    setError('')
    try {
      await work((next) => mine() && (setPhase(next), true))
    } catch (e) {
      if (mine()) setError((e as Error).message)
    } finally {
      if (mine()) {
        active.current = null
        setPhase(null)
      }
    }
  }
  const cancel = () => {
    if (phase === 'changing') return
    active.current = null
    onCancel()
  }
  return { phase, busy: phase !== null, changing: phase === 'changing', error, setError, run, cancel }
}

type NameProps = {
  title: string
  body?: string
  label: string
  initial?: string
  confirmLabel: string
  onCancel: () => void
  /** 실패하면 까닭을 담은 오류를 던진다 — 창에 보인다 */
  onSubmit: (name: string) => Promise<void>
}

/** 이름 하나를 받는 창 — 새 폴더, 책과 폴더의 이름 바꾸기. */
export function NameDialog({ title, body, label, initial = '', confirmLabel, onCancel, onSubmit }: NameProps) {
  const [name, setName] = useState(initial)
  const action = useDialogAction(onCancel)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => {
    input.current?.select()
    input.current?.focus()
  }, [])
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (name.trim()) await action.run(() => onSubmit(name.trim()))
    else action.setError(`${label}을 입력하세요.`)
    input.current?.focus()
  }
  return (
    <Modal labelledBy="name-dialog-title" onCancel={action.cancel}>
      <h2 id="name-dialog-title">{title}</h2>
      {body && (
        <p>
          <Prose>{body}</Prose>
        </p>
      )}
      <form className="field" onSubmit={submit} noValidate>
        <label htmlFor="name-dialog-input">{label}</label>
        <input
          id="name-dialog-input"
          name="name-dialog-input"
          ref={input}
          className="input"
          value={name}
          readOnly={action.changing}
          onChange={(e) => {
            setName(e.target.value)
            action.setError('')
          }}
          maxLength={NAME_MAX}
          autoComplete="off"
          spellCheck={false}
          aria-invalid={!!action.error}
          aria-describedby={action.error ? 'name-dialog-error' : undefined}
        />
        {action.error && (
          <span className="error-text" id="name-dialog-error" role="alert">
            {action.error}
          </span>
        )}
        <div className="row">
          <button className="btn" type="button" onClick={action.cancel} disabled={action.changing}>
            취소
          </button>
          <button className="btn primary" type="submit" disabled={action.busy}>
            {action.busy && <span className="spinner" aria-hidden="true" />}
            {confirmLabel}
          </button>
        </div>
      </form>
    </Modal>
  )
}

/** 책장 폴더 만들기 — 이름만 받는다. */
export function NewFolderDialog({ onCancel, onCreated }: { onCancel: () => void; onCreated: (folder: ShelfFolder) => void }) {
  const { refreshBooks } = useApp()
  return (
    <NameDialog
      title="새 폴더 만들기"
      label="폴더 이름"
      confirmLabel="만들기"
      onCancel={onCancel}
      onSubmit={async (name) => {
        const folder = await post<ShelfFolder>('/api/folders', { name })
        await refreshBooks()
        onCreated(folder)
      }}
    />
  )
}

type PickProps = {
  title: string
  children: ReactNode
  /** 폴더 고르기 창의 제목 */
  pickTitle: string
  /** 압축 파일 고르기 창의 제목 — 주면 압축 파일도 고를 수 있다 */
  archiveTitle?: string
  /** 압축 파일 고르기를 기본 단추로 */
  archiveFirst?: boolean
  several?: boolean
  /** 경로를 적는 칸부터 연다 — 고르기 창을 띄울 수 없을 때 */
  typing?: boolean
  onCancel: () => void
  /** 고른 것으로 할 일 — 실패하면 까닭을 담은 오류를 던진다. 창에 보이고 다른 것을 고를 수 있다 */
  onPicked: (paths: string[]) => Promise<void>
}

/** 무슨 폴더나 압축 파일을 고를지 알려 주고 고르게 하는 창. Windows의 고르기 창을 띄울 수 없으면 경로를 적게 한다. */
export function PickFolderDialog({ title, children, pickTitle, archiveTitle, archiveFirst, several, typing: typed = false, onCancel, onPicked }: PickProps) {
  const [typing, setTyping] = useState(typed)
  const [path, setPath] = useState('')
  const [pickingArchives, setPickingArchives] = useState(false)
  const action = useDialogAction(onCancel)
  const first = useRef<HTMLButtonElement & HTMLInputElement>(null)
  useEffect(() => {
    first.current?.focus()
  }, [typing])

  const pick = (archives: boolean) => {
    if (action.busy) return
    setPickingArchives(archives)
    action.run(async (to) => {
      try {
        const paths = await pickPaths(archives && archiveTitle ? archiveTitle : pickTitle, { archives, several })
        if (paths.length && to('changing')) await onPicked(paths)
      } catch (e) {
        if (e instanceof ApiError && e.status === NO_PICKER) setTyping(true)
        throw e
      }
    }, 'picking')
  }
  const what = archiveTitle ? '폴더나 압축 파일' : '폴더'
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (path.trim()) action.run(() => onPicked([path.trim()]))
    else action.setError(`${what}의 경로를 입력하세요.`)
  }
  const pickButton = (archives: boolean, primary: boolean) => {
    const mine = action.busy && pickingArchives === archives
    const icon = archives ? <ArchiveIcon /> : <FolderIcon />
    return (
      <button className={`btn${primary ? ' primary' : ''}`} type="button" ref={primary ? first : undefined} onClick={() => pick(archives)} disabled={action.busy}>
        {mine ? <span className="spinner" aria-hidden="true" /> : icon}
        {mine && action.changing ? '확인하는 중…' : archives ? '압축 파일 고르기…' : '폴더 고르기…'}
      </button>
    )
  }

  return (
    <Modal labelledBy="pick-dialog-title" onCancel={action.cancel}>
      <h2 id="pick-dialog-title">{title}</h2>
      {children}
      <form className="field" onSubmit={submit} noValidate>
        {typing && (
          <>
            <label htmlFor="pick-dialog-path">{what} 경로</label>
            <input
              id="pick-dialog-path"
              name="pick-dialog-path"
              ref={first}
              className="input"
              value={path}
              readOnly={action.changing}
              onChange={(e) => {
                setPath(e.target.value)
                action.setError('')
              }}
              placeholder="D:\만화\예시 만화 03권…"
              autoComplete="off"
              spellCheck={false}
            />
          </>
        )}
        {action.error && (
          <span className="error-text" role="alert">
            <Prose>{action.error}</Prose>
          </span>
        )}
        <div className="row">
          <button className="btn" type="button" onClick={action.cancel} disabled={action.changing}>
            취소
          </button>
          {typing ? (
            <button className="btn primary" type="submit" disabled={action.busy}>
              {action.busy && <span className="spinner" aria-hidden="true" />}
              확인
            </button>
          ) : (
            <>
              {archiveTitle && pickButton(!archiveFirst, false)}
              {pickButton(!!archiveTitle && !!archiveFirst, true)}
            </>
          )}
        </div>
      </form>
    </Modal>
  )
}

type MoveProps = {
  /** 옮길 책 */
  bookIds: string[]
  /** 지금 든 폴더 — 고를 목록에서 뺀다 (폴더에 넣지 않은 책이면 빈 글) */
  fromId: string
  /** 창 제목 */
  title: string
  onCancel: () => void
  onMoved: (where: string, books: Book[], failed: Failed) => void
}

const OUTSIDE = '' // 폴더에 넣지 않기
const NEW = 'new' // 새 폴더 만들기

/** 책을 옮길 책장 폴더를 고르는 창 — 번역본만 옮기고 원본은 그대로 둔다. 새 폴더를 만들어 옮길 수도 있다. */
export function MoveDialog({ bookIds, fromId, title, onCancel, onMoved }: MoveProps) {
  const { books, shelfFolders, refreshBooks } = useApp()
  // 창이 떠 있는 동안 목록이 바뀌어도 고르던 줄이 움직이지 않게 처음 목록을 쓴다
  const [folders] = useState(() => groupFolders(books, shelfFolders).filter((folder) => folder.id !== fromId))
  const [target, setTarget] = useState(folders[0]?.id ?? (fromId ? OUTSIDE : NEW))
  const [name, setName] = useState('')
  const action = useDialogAction(onCancel)
  const listRef = useRef<HTMLDivElement>(null)
  const nameRef = useRef<HTMLInputElement>(null)
  const made = useRef<{ wanted: string; folder: ShelfFolder } | null>(null) // 옮기지 못하고 다시 누르면 앞서 만든 새 폴더를 쓴다
  useEffect(() => {
    listRef.current?.querySelector<HTMLInputElement>('input:checked')?.focus()
  }, [])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (target === NEW && !name.trim()) {
      action.setError('새 폴더의 이름을 입력하세요.')
      nameRef.current?.focus()
      return
    }
    await action.run(async () => {
      const wanted = name.trim()
      if (target === NEW && made.current?.wanted !== wanted) made.current = { wanted, folder: await post<ShelfFolder>('/api/folders', { name: wanted }) }
      const folder = target === NEW ? made.current?.folder : folders.find((f) => f.id === target)
      const result = await post<{ books: Book[]; failed: Failed }>('/api/books/move', { book_ids: bookIds, folder_id: folder?.id ?? null })
      await refreshBooks()
      if (!result.books.length) throw new Error(failedLine(result.failed, '옮기지'))
      onMoved(folder ? `‘${folder.title}’ 폴더로` : '폴더 밖으로', result.books, result.failed)
    })
  }

  const option = (id: string, label: string, count: string) => (
    <label key={id}>
      <input
        type="radio"
        name="move-target"
        checked={target === id}
        disabled={action.changing}
        onChange={() => {
          setTarget(id)
          action.setError('')
        }}
      />
      <span className="name">{label}</span>
      {count && <span className="num">{count}</span>}
    </label>
  )
  return (
    <Modal labelledBy="move-dialog-title" onCancel={action.cancel}>
      <h2 id="move-dialog-title">{title}</h2>
      <p>
        <Prose>번역본만 옮깁니다. 원본은 그대로 둡니다.</Prose>
      </p>
      <form className="field" onSubmit={submit} noValidate>
        <div className="folder-pick" role="radiogroup" aria-labelledby="move-dialog-title" ref={listRef}>
          {folders.map((folder) => option(folder.id, folder.title, folder.books.length ? `${folder.books.length}권` : '빈 폴더'))}
          {fromId && option(OUTSIDE, '폴더에 넣지 않기', '')}
          {option(NEW, '새 폴더 만들기', '')}
        </div>
        {target === NEW && (
          <>
            <label htmlFor="move-new-name">폴더 이름</label>
            <input
              id="move-new-name"
              name="move-new-name"
              ref={nameRef}
              className="input"
              value={name}
              readOnly={action.changing}
              onChange={(e) => {
                setName(e.target.value)
                action.setError('')
              }}
              maxLength={NAME_MAX}
              autoComplete="off"
              spellCheck={false}
            />
          </>
        )}
        {action.error && (
          <span className="error-text" role="alert">
            {action.error}
          </span>
        )}
        <div className="row">
          <button className="btn" type="button" onClick={action.cancel} disabled={action.changing}>
            취소
          </button>
          <button className="btn primary" type="submit" disabled={action.busy}>
            {action.busy && <span className="spinner" aria-hidden="true" />}
            옮기기
          </button>
        </div>
      </form>
    </Modal>
  )
}

type ExportProps = { folder: Folder; onCancel: () => void; onStarted: () => void }

/** 폴더에서 모든 쪽을 완성한 책들을 파일 하나로 내보내는 창 — 권마다 CBZ로 담을지 그림 폴더로 담을지 고른다. */
export function ExportFolderDialog({ folder, onCancel, onStarted }: ExportProps) {
  const [format, setFormat] = useState<ExportFormat>('cbz')
  const formRef = useRef<HTMLFormElement>(null)
  useEffect(() => {
    formRef.current?.querySelector<HTMLInputElement>('input:checked')?.focus()
  }, [])
  const ready = folder.books.filter((book) => book.complete)
  const left = folder.books.filter((book) => !book.complete)
  const edited = ready.reduce((sum, book) => sum + book.edited_count, 0)
  const option = (value: ExportFormat, label: string, note: string) => (
    <label>
      <input type="radio" name="export-format" checked={format === value} onChange={() => setFormat(value)} />
      <span className="name">{label}</span>
      <span className="num">{note}</span>
    </label>
  )
  return (
    <Modal labelledBy="export-dialog-title" onCancel={onCancel}>
      <h2 id="export-dialog-title">{`번역본 ${ready.length}권을 내보낼까요?`}</h2>
      <p>
        <Prose>
          {[
            'ZIP 파일 하나로 묶어 내려받습니다. 완성된 그림만 담습니다.',
            left.length > 0 && `아직 덜 끝난 ${left.length}권은 빠집니다.`,
            edited > 0 && `고친 대사가 아직 그림에 들어가지 않은 ${edited}쪽은 고치기 전 그림으로 담깁니다.`,
          ].filter(Boolean).join(' ')}
        </Prose>
      </p>
      {left.length > 0 && <span className="made-path">빠지는 책: {left.map((book) => book.title).join(', ')}</span>}
      <form
        className="field"
        ref={formRef}
        onSubmit={(event) => {
          event.preventDefault()
          downloadExport(`folders/${folder.id}`, format)
          onStarted()
        }}
      >
        <div className="folder-pick" role="radiogroup" aria-labelledby="export-dialog-title">
          {option('cbz', '권마다 CBZ 파일로', '만화 뷰어용')}
          {option('zip', '권마다 폴더로', '그림 파일')}
        </div>
        <div className="row">
          <button className="btn" type="button" onClick={onCancel}>
            취소
          </button>
          <button className="btn primary" type="submit">
            내보내기
          </button>
        </div>
      </form>
    </Modal>
  )
}
