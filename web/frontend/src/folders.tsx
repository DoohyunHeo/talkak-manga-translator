import type { Book, ShelfFolder, Work } from './api'
import { bookProgress, Cover, statusLine } from './bookStatus'
import { CheckIcon } from './icons'

/** 책장 폴더(디스크의 실제 폴더 dir)와 그 안의 책 — 책이 없는 빈 폴더도 있다. */
export type Folder = { id: string; title: string; dir: string; books: Book[] }

/** 폴더 안에서 책을 놓는 차례 — 이름의 숫자 순. */
const byTitle = (a: Book, b: Book) => a.title.localeCompare(b.title, 'ko', { numeric: true })

/** 같은 폴더에서 이 책 다음에 놓인 책 — 마지막 책이면 null. */
export function nextVolume(books: Book[], book: Book): Book | null {
  const siblings = books.filter((other) => other.folder_id === book.folder_id).sort(byTitle)
  const at = siblings.findIndex((other) => other.id === book.id)
  return at < 0 ? null : (siblings[at + 1] ?? null)
}

/** 책 목록(최근에 연 책부터)을 책장 폴더에 담는다 — 폴더는 가장 최근에 연 책 순, 빈 폴더는 그 뒤에 새로 만든 것부터.
 * 폴더 안은 이름의 숫자 순. */
export function groupFolders(books: Book[], shelfFolders: ShelfFolder[]): Folder[] {
  const dirs = new Map(shelfFolders.map((folder) => [folder.id, folder.dir]))
  const folders = new Map<string, Folder>()
  for (const book of books) {
    let folder = folders.get(book.folder_id)
    if (!folder) {
      folder = { id: book.folder_id, title: book.folder_title, dir: dirs.get(book.folder_id) ?? '', books: [] }
      folders.set(folder.id, folder)
    }
    folder.books.push(book)
  }
  for (const folder of folders.values()) folder.books.sort(byTitle)
  const empty = shelfFolders
    .filter((folder) => !folders.has(folder.id))
    .sort((a, b) => b.created_at - a.created_at)
    .map((folder) => ({ id: folder.id, title: folder.title, dir: folder.dir, books: [] }))
  return [...folders.values(), ...empty]
}

/** 표지 아래에서부터 덮는 망점 — 아직 안 쓴 만큼 (0~1, 통째로면 whole). */
function Veil({ left }: { left: number }) {
  if (left <= 0) return null
  return <span className={`cover-veil${left >= 1 ? ' whole' : ''}`} style={{ height: `${Math.round(left * 100)}%` }} aria-hidden="true" />
}

type TileProps = {
  book: Book
  work: Work
  /** 주면 고르는 중 — 책을 여는 대신 누를 때마다 고르고 뺀다 */
  onPick?: () => void
  picked?: boolean
}

/** 책 한 권 — 표지, 제목, 한 줄 상태. */
export function BookTile({ book, work, onPick, picked }: TileProps) {
  const line = statusLine(book, work)
  const progress = bookProgress(book, work.job)
  // 아직 안 쓴 만큼을 표지 아래에서부터 덮는다 — 시작 전인 책은 통째로
  const left = progress !== null ? 1 - progress : book.status === 'new' ? 1 : 0
  const body = (
    <>
      <div className="sheet">
        <Cover book={book} width={320} />
        <Veil left={left} />
        {onPick && <span className="pick-mark">{picked && <CheckIcon size={20} />}</span>}
      </div>
      <b>{book.title}</b>
      <span className={`num ${line.tone}`}>{line.text}</span>
    </>
  )
  if (onPick) {
    return (
      <button type="button" className="shelf-item pick" role="checkbox" aria-checked={!!picked} onClick={onPick}>
        {body}
      </button>
    )
  }
  return (
    <a className="shelf-item" href={`#/book/${book.id}`}>
      {body}
    </a>
  )
}

/** 폴더 안에서 번역이 끝난 책 수. */
export const finishedCount = (folder: Folder) => folder.books.filter((book) => book.status === 'done').length

/** 폴더 한 줄 상태 — 번역 중인 책이 있으면 그 책의 진행, 한 권뿐이면 그 책의 상태, 아니면 몇 권 가운데 몇 권이 끝났는지. */
function folderLine(folder: Folder, work: Work): { text: string; tone: string } {
  if (!folder.books.length) return { text: '빈 폴더', tone: '' }
  const { job } = work
  const running = job?.status === 'running' ? folder.books.find((book) => book.id === job.book_id) : undefined
  if (running) return statusLine(running, work)
  if (folder.books.length === 1) return statusLine(folder.books[0], work)
  const finished = finishedCount(folder)
  const count = folder.books.length
  if (finished === count) return { text: `${count}권 모두 완료`, tone: '' }
  const started = folder.books.some((book) => book.typeset_count > 0)
  return { text: started ? `${count}권 가운데 ${finished}권 완료` : `${count}권, 시작 전`, tone: '' }
}

/** 폴더 하나 — 첫 책의 표지를 맨 위에 둔 책 더미, 폴더 이름, 한 줄 상태. 빈 폴더는 점선 자리만. */
export function FolderTile({ folder, work }: { folder: Folder; work: Work }) {
  const line = folderLine(folder, work)
  const pages = folder.books.reduce((sum, book) => sum + book.page_count, 0)
  const written = folder.books.reduce((sum, book) => sum + book.typeset_count, 0)
  const left = pages ? 1 - written / pages : 0
  // 더미로 겹쳐 보이는 장 수 — 한 권이면 겹치지 않는다
  const depth = Math.min(folder.books.length, 3)
  return (
    <a className={`shelf-item folder ${depth ? `depth-${depth}` : 'empty'}`} href={`#/folder/${folder.id}`}>
      <div className="sheet">
        {folder.books.length > 0 && <Cover book={folder.books[0]} width={320} />}
        <Veil left={left} />
      </div>
      <b>{folder.title}</b>
      <span className={`num ${line.tone}`}>{line.text}</span>
    </a>
  )
}
