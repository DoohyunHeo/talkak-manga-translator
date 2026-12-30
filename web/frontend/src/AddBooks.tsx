import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { ApiError, post, type Added, type ShelfFolder } from './api'
import { useApp } from './App'
import { failedLine, NO_PICKER, PickFolderDialog, pickPaths } from './FolderDialogs'
import { go } from './hooks'
import { PlusIcon } from './icons'
import { MoreMenu } from './MoreMenu'
import { Prose } from './Prose'
import type { ToastAction, Tone } from './Toasts'

// 쪽으로 보는 그림과 압축 파일의 이름 — 서버와 같다 (src/page_source.py)
const PAGE_FILE = /^[^.].*\.(jpe?g|png|webp|bmp|tiff?)$/i
const ARCHIVE = /^(?!\._).*\.(zip|cbz)$/i
const NEEDS_UNPACKING = /^(?!\._).*\.(rar|cbr|7z|cb7)$/i
const isOurs = (name: string) => [PAGE_FILE, ARCHIVE, NEEDS_UNPACKING].some((kind) => kind.test(name))
const MOST_FILES = 50_000

type PageFile = [path: string, size: number, modified: number]
type Dropped = { name: string; files: PageFile[] }

const listed = (directory: FileSystemDirectoryEntry) => {
  const reader = directory.createReader()
  return new Promise<FileSystemEntry[]>((resolve, reject) => {
    const all: FileSystemEntry[] = []
    // 한 번에 100개까지만 준다 — 빈 목록이 올 때까지 되풀이한다
    const more = () =>
      reader.readEntries((entries) => {
        all.push(...entries)
        if (entries.length) more()
        else resolve(all)
      }, reject)
    more()
  })
}

const fileOf = (entry: FileSystemFileEntry) => new Promise<File>((resolve, reject) => entry.file(resolve, reject))

/** 놓은 폴더 안의 그림과 압축 파일마다 폴더 안 경로와 크기, 수정 시각 — 내용은 읽지 않는다. */
async function pageFiles(root: FileSystemDirectoryEntry): Promise<PageFile[]> {
  const found: PageFile[] = []
  const walk = async (directory: FileSystemDirectoryEntry) => {
    const entries = await listed(directory)
    const pages = entries.filter((entry): entry is FileSystemFileEntry => entry.isFile && isOurs(entry.name))
    if (found.length + pages.length > MOST_FILES) throw new Error('놓은 폴더에 파일이 너무 많습니다. 작품 폴더를 하나씩 놓아 주세요.')
    const files = await Promise.all(pages.map(fileOf))
    files.forEach((file, at) => found.push([pages[at].fullPath.slice(root.fullPath.length + 1), file.size, file.lastModified]))
    for (const entry of entries) if (entry.isDirectory) await walk(entry as FileSystemDirectoryEntry)
  }
  await walk(root)
  return found
}

type Needs = {
  toast: (text: string, tone?: Tone, action?: ToastAction) => void
  refreshBooks: () => Promise<void>
}
/** 놓는 곳 — 책장 폴더 안이면 그 폴더, 받을 수 없는 화면이면 blocked. */
type Place = { folder: ShelfFolder | null; blocked: boolean }

type AddMenuProps = { className?: string; face?: ReactNode }

/** ‘만화 넣기’ 단추 — 누르면 폴더와 압축 파일 가운데 무엇을 고를지 묻는다. Windows의 폴더 고르기 창에는 압축 파일이 보이지
 * 않아 창이 둘이다. */
export function AddMenu({ className = 'btn primary', face }: AddMenuProps) {
  const { adding, addBooks } = useApp()
  return (
    <div className="add-menu">
      <MoreMenu
        label="만화 넣기"
        className={className}
        busy={adding}
        face={
          <>
            {adding ? <span className="spinner" aria-hidden="true" /> : <PlusIcon size={face ? 22 : 18} />}
            {face ?? '만화 넣기'}
          </>
        }
      >
        <button role="menuitem" onClick={() => addBooks(false)}>
          폴더 고르기…
        </button>
        <button role="menuitem" onClick={() => addBooks(true)}>
          압축 파일(zip, cbz) 고르기…
        </button>
      </MoreMenu>
    </div>
  )
}

/** 만화 넣기 — 단추로 폴더나 압축 파일을 고르거나 화면 어디에든 끌어다 놓는다. 원본은 제자리에 두고 위치만 적는다.
 * layer는 화면 위에 그릴 것(놓을 자리 표시, 위치를 찾지 못한 것을 고르는 창). */
export function useAddBooks({ toast, refreshBooks }: Needs, { folder, blocked }: Place) {
  const [adding, setAdding] = useState(false)
  const working = useRef(false)
  const [over, setOver] = useState(false) // 파일을 끌고 화면 위에 있는지
  const [reading, setReading] = useState(false) // 놓은 것을 살펴보는 중
  const [asking, setAsking] = useState<{ names: string[]; typing: boolean; folder: ShelfFolder | null } | null>(null)

  const run = useCallback(
    async (work: () => Promise<void>) => {
      if (working.current) return
      working.current = true
      setAdding(true)
      try {
        await work()
      } catch (e) {
        toast((e as Error).message, 'error')
      } finally {
        working.current = false
        setAdding(false)
      }
    },
    [toast],
  )

  /** 넣은 결과를 알리고 넣은 책이 있는 화면으로 간다. */
  const finish = useCallback(
    async (result: Added, target: ShelfFolder | null) => {
      const { added, already, linked, resumed, failed, left_out: leftOut } = result
      const fresh = added.length + resumed.length
      const books = [...added, ...resumed, ...linked, ...already]
      await refreshBooks()
      if (failed.length) toast(failedLine(failed, '넣지'), 'error')
      if (leftOut.length)
        toast(
          `어느 책에도 넣지 않은 그림이 있습니다: ${leftOut.map(({ title, pages }) => `‘${title}’ ${pages}쪽`).join(', ')}. 필요하면 그 그림만 든 폴더를 따로 넣으세요.`,
          'error',
        )
      const lines = []
      if (fresh > 1 || (fresh && target)) lines.push(`책 ${fresh}권을 넣었습니다.`)
      if (resumed.length) lines.push(fresh > 1 ? `그중 ${resumed.length}권은 전에 번역해 둔 것을 이어받았습니다.` : '전에 번역해 둔 것을 이어받았습니다.')
      if (linked.length) lines.push(linked.length > 1 ? `${linked.length}권은 원본 위치를 다시 연결했습니다.` : `‘${linked[0].title}’의 원본 위치를 다시 연결했습니다.`)
      if (already.length) lines.push(already.length > 1 ? `${already.length}권은 이미 책장에 있습니다.` : '이미 책장에 있는 책입니다.')
      if (lines.length) toast(lines.join(' '))
      if (!books.length || (target && (fresh || books.length > 1))) return
      const folders = new Set(books.map((book) => book.folder_id))
      if (books.length === 1) go(`book/${books[0].id}`)
      else go(folders.size === 1 && books[0].folder_id ? `folder/${books[0].folder_id}` : '')
    },
    [refreshBooks, toast],
  )

  const add = useCallback(
    async (paths: string[], target: ShelfFolder | null) =>
      finish(await post<Added>('/api/books', { paths, folder_id: target?.id ?? null }), target),
    [finish],
  )

  /** 고르기 창을 열어 고른 폴더들(archives면 압축 파일들)을 넣는다. */
  const pick = useCallback(
    (archives: boolean) =>
      run(async () => {
        try {
          const title = `${archives ? '만화 압축 파일' : '만화 폴더'} 고르기 (여러 개를 함께 골라도 됩니다)`
          const paths = await pickPaths(title, { archives, several: true, preload: true })
          if (paths.length) await add(paths, folder)
        } catch (e) {
          if (!(e instanceof ApiError && e.status === NO_PICKER)) throw e
          setAsking({ names: [], typing: true, folder })
        }
      }),
    [run, add, folder],
  )

  const take = useCallback(
    async (entries: FileSystemEntry[]) => {
      const usable = entries.filter((entry) => entry.isDirectory || ARCHIVE.test(entry.name))
      if (entries.some((entry) => entry.isFile && NEEDS_UNPACKING.test(entry.name)))
        toast('RAR과 7Z는 바로 넣을 수 없습니다. 압축을 풀어 폴더로 넣어 주세요. ZIP과 CBZ는 바로 넣을 수 있습니다.', 'error')
      else if (usable.length < entries.length || !entries.length) toast('만화 그림이 든 폴더나 압축 파일(zip, cbz)을 놓아 주세요.', 'error')
      if (!usable.length) return
      await run(async () => {
        setReading(true)
        try {
          const items: Dropped[] = []
          for (const entry of usable) {
            if (entry.isDirectory) items.push({ name: entry.name, files: await pageFiles(entry as FileSystemDirectoryEntry) })
            else {
              const file = await fileOf(entry as FileSystemFileEntry)
              items.push({ name: entry.name, files: [['', file.size, file.lastModified]] })
            }
          }
          const full = items.filter((item) => item.files.length)
          const empty = items.filter((item) => !item.files.length)
          if (empty.length) toast(`만화 그림 파일이 없는 폴더입니다: ${empty.map((item) => item.name).join(', ')}`, 'error')
          if (!full.length) return
          const { missing, ...result } = await post<Added & { missing: string[] }>('/api/books/dropped', { items: full, folder_id: folder?.id ?? null })
          await finish(result, folder)
          if (missing.length) setAsking({ names: missing, typing: false, folder })
        } catch (e) {
          throw e instanceof DOMException ? new Error('놓은 것을 읽지 못했습니다. ‘만화 넣기’로 골라 주세요.') : e
        } finally {
          setReading(false)
        }
      })
    },
    [run, finish, folder, toast],
  )

  // 놓은 것이 새 탭으로 열리지 않게 창 전체에서 받는다. 이 화면 안의 그림을 끄는 것은 넣기로 보지 않는다
  const live = useRef({ blocked, take })
  live.current = { blocked, take }
  useEffect(() => {
    let inside = false
    const fromOutside = (e: DragEvent) => !inside && !!e.dataTransfer?.types.includes('Files')
    const closed = () => live.current.blocked || working.current || !!document.querySelector('[role="dialog"]')
    const onStart = () => { inside = true }
    const onEnd = () => { inside = false }
    const onOver = (e: DragEvent) => {
      if (!fromOutside(e)) return
      e.preventDefault()
      // 복사하지 않으므로 ‘바로 가기’ 모양으로 — 끌어온 프로그램이 그것을 허락하지 않으면 놓이지 않으니 복사 모양으로
      const linkable = /link|all/i.test(e.dataTransfer!.effectAllowed)
      e.dataTransfer!.dropEffect = closed() ? 'none' : linkable ? 'link' : 'copy'
      setOver(!closed())
    }
    const onLeave = (e: DragEvent) => {
      if (!e.relatedTarget) setOver(false)
    }
    const onDrop = (e: DragEvent) => {
      if (!fromOutside(e)) return
      e.preventDefault()
      setOver(false)
      if (closed()) return
      // 놓은 것의 목록은 이 함수가 끝나기 전에만 읽을 수 있다
      const entries = Array.from(e.dataTransfer!.items).flatMap((item) => item.webkitGetAsEntry() ?? [])
      live.current.take(entries)
    }
    const handlers = { dragstart: onStart, dragend: onEnd, dragenter: onOver, dragover: onOver, dragleave: onLeave, drop: onDrop }
    const entries = Object.entries(handlers) as [keyof typeof handlers, (e: DragEvent) => void][]
    for (const [name, handler] of entries) window.addEventListener(name, handler)
    return () => {
      for (const [name, handler] of entries) window.removeEventListener(name, handler)
    }
  }, [])

  const layer = (
    <>
      {(over || reading) && (
        <div className="drop-layer" role="status">
          <div>
            {reading && <span className="spinner" aria-hidden="true" />}
            <b>{reading ? '놓은 만화를 살펴보는 중…' : folder ? `‘${folder.title}’에 만화 넣기` : '책장에 만화 넣기'}</b>
            {!reading && <span>만화 폴더나 압축 파일(zip, cbz)을 여기에 놓으세요. 원본은 지금 자리에 그대로 둡니다.</span>}
          </div>
        </div>
      )}
      {asking && (
        <PickFolderDialog
          title={asking.typing ? '만화 넣기' : '한 번 더 골라 주세요'}
          pickTitle={asking.typing ? '만화 폴더 고르기' : `놓은 폴더 고르기: ${asking.names.join(', ')}`}
          archiveTitle={asking.typing ? '만화 압축 파일 고르기' : `놓은 압축 파일 고르기: ${asking.names.join(', ')}`}
          archiveFirst={asking.names.length > 0 && asking.names.every((name) => ARCHIVE.test(name))}
          typing={asking.typing}
          several
          onCancel={() => setAsking(null)}
          onPicked={async (paths) => {
            const target = asking.folder
            const result = await post<Added>('/api/books', { paths, folder_id: target?.id ?? null })
            if (result.failed.length && result.failed.length === paths.length) throw new Error(failedLine(result.failed, '넣지'))
            setAsking(null)
            await finish(result, target)
          }}
        >
          <p>
            <Prose>
              {asking.typing
                ? '만화 그림이 든 폴더나 압축 파일(zip, cbz)의 경로를 입력하세요. 권마다 나뉘어 있으면 그 위의 작품 폴더를 입력해도 됩니다.'
                : '놓은 만화가 이 컴퓨터의 어디에 있는지 확인하지 못했습니다. 아래 만화를 직접 골라 주세요.'}
            </Prose>
          </p>
          {asking.names.length > 0 && (
            <ul className="missing-folders">
              {asking.names.map((name, at) => (
                <li key={at}>{name}</li>
              ))}
            </ul>
          )}
        </PickFolderDialog>
      )}
    </>
  )
  return { adding, pick, layer }
}
