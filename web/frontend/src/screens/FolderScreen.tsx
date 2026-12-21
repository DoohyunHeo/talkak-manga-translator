import { useEffect, useState } from 'react'
import { api, post, type Job } from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { failedLine, ImportDialog, MoveDialog } from '../FolderDialogs'
import { BookTile, finishedCount, groupFolders } from '../folders'
import { go, useDocumentTitle } from '../hooks'
import { ChevronLeft, PlusIcon } from '../icons'
import { MoreMenu } from '../MoreMenu'
import { Prose } from '../Prose'

type Open = null | 'import' | 'move' | 'remove'

/** 책장 폴더 하나 — 그 안의 책들. 책 폴더를 가져오고, 골라서 다른 폴더로 옮기고, 남은 책을 한 번에 차례로 번역한다. */
export function FolderScreen({ id }: { id: string }) {
  const { books, shelfFolders, booksLoaded, job, refreshBooks, toast } = useApp()
  const [queueing, setQueueing] = useState(false)
  const [open, setOpen] = useState<Open>(null)
  // 옮길 책을 고르는 중이면 고른 책들, 아니면 null
  const [picked, setPicked] = useState<Set<string> | null>(null)
  const folder = groupFolders(books, shelfFolders).find((f) => f.id === id)
  useDocumentTitle(folder?.title ?? '')

  // 책장에 없는 폴더(책장에서 뺐거나 주소가 틀림)면 책장으로
  const gone = booksLoaded && !folder
  useEffect(() => {
    if (gone) go('')
  }, [gone])
  if (!folder) return null

  const running = job?.status === 'running'
  const busyIds = new Set(running ? [job.book_id, ...(job.queue ?? []).map((item) => item.book_id)] : [])
  const working = folder.books.some((book) => running && book.id === job.book_id)
  const todo = folder.books.filter((book) => book.status !== 'done' && book.status !== 'missing' && !busyIds.has(book.id))
  const finished = finishedCount(folder)
  const count = folder.books.length
  // 고르는 동안 책장에서 빠진 책은 세지 않는다
  const pickedIds = picked ? folder.books.filter((book) => picked.has(book.id)).map((book) => book.id) : []

  const queueAll = async () => {
    if (queueing) return
    setQueueing(true)
    try {
      const result = await post<{ added: number; job: Job | null }>('/api/queue', {
        book_ids: todo.map((book) => book.id),
        mode: 'resume',
      })
      toast(
        !result.added
          ? '새로 추가한 책이 없습니다. 이미 작업 중이거나 대기 중입니다.'
          : running
            ? `${result.added}권을 대기열에 추가했습니다.`
            : `${result.added}권을 차례로 번역합니다.`,
      )
      if (!running && result.job?.status === 'running') go(`book/${result.job.book_id}`)
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setQueueing(false)
    }
  }

  const openInExplorer = async () => {
    try {
      await post(`/api/folders/${folder.id}/open`)
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  const remove = async () => {
    setOpen(null)
    try {
      await api(`/api/folders/${folder.id}`, { method: 'DELETE' })
      await refreshBooks()
      toast(`‘${folder.title}’ 폴더를 책장에서 뺐습니다.`)
      go('')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  const togglePick = (bookId: string) => {
    const next = new Set(picked)
    if (!next.delete(bookId)) next.add(bookId)
    setPicked(next)
  }

  return (
    <>
      <header className="book-head">
        <div className="titles">
          <a className="crumb" href="#/">
            <ChevronLeft />
            책장
          </a>
          <h1>{folder.title}</h1>
          <div className="facts" aria-live="polite">
            {picked ? (
              <span className="num active">{pickedIds.length ? `${pickedIds.length}권 고름` : '옮길 책을 고르세요'}</span>
            ) : (
              <>
                {count > 0 && <span className="num">{count}권</span>}
                {count > 0 && <span className="num">{finished === count ? '모두 완료' : `${finished}권 완료`}</span>}
                <span className="path">{folder.dir}</span>
              </>
            )}
          </div>
        </div>
        {picked ? (
          <div className="actions">
            <button className="btn" onClick={() => setPicked(null)}>
              취소
            </button>
            <button
              className="btn"
              onClick={() => setPicked(new Set(pickedIds.length === count ? [] : folder.books.map((book) => book.id)))}
            >
              {pickedIds.length === count ? '모두 선택 해제' : '모두 선택'}
            </button>
            <button className="btn primary" onClick={() => setOpen('move')} disabled={!pickedIds.length}>
              다른 폴더로 옮기기…
            </button>
          </div>
        ) : (
          <div className="actions">
            <button className="btn" onClick={() => setOpen('import')}>
              <PlusIcon />
              책 가져오기…
            </button>
            {count > 0 && (
              <button className="btn" onClick={() => setPicked(new Set())}>
                책 옮기기
              </button>
            )}
            {todo.length > 0 && (
              <button className="btn primary" onClick={queueAll} aria-disabled={queueing}>
                {queueing && <span className="spinner" aria-hidden="true" />}
                {running ? `${todo.length}권 대기열에 추가` : `남은 ${todo.length}권 번역 시작`}
              </button>
            )}
            <MoreMenu>
              <button role="menuitem" onClick={openInExplorer}>
                탐색기에서 폴더 열기
              </button>
              <button role="menuitem" className="danger" onClick={() => setOpen('remove')} disabled={working} title={working ? '작업 중인 책이 있습니다' : undefined}>
                책장에서 빼기…
              </button>
            </MoreMenu>
          </div>
        )}
      </header>

      {count ? (
        <section aria-label="책 목록">
          <div className="shelf">
            {folder.books.map((book) => (
              <BookTile
                key={book.id}
                book={book}
                job={job}
                onPick={picked ? () => togglePick(book.id) : undefined}
                picked={picked?.has(book.id)}
              />
            ))}
          </div>
        </section>
      ) : (
        <section className="empty-folder" aria-label="책 목록">
          <p>
            <Prose>아직 책이 없습니다. ‘책 가져오기’로 책 폴더를 고르면 이 폴더 안으로 옮겨 옵니다.</Prose>
          </p>
        </section>
      )}

      {open === 'import' && (
        <ImportDialog
          folder={folder}
          onCancel={() => setOpen(null)}
          onDone={(result) => {
            setOpen(null)
            toast(`${result.books.length}권을 ‘${folder.title}’ 폴더로 가져왔습니다.`)
            if (result.failed.length) toast(failedLine(result.failed), 'error')
          }}
        />
      )}
      {open === 'move' && (
        <MoveDialog
          bookIds={pickedIds}
          fromId={folder.id}
          title={`책 ${pickedIds.length}권을 어느 폴더로 옮길까요?`}
          onCancel={() => setOpen(null)}
          onMoved={(target, result) => {
            setOpen(null)
            setPicked(null)
            toast(`${result.books.length}권을 ‘${target.title}’ 폴더로 옮겼습니다.`)
            if (result.failed.length) toast(failedLine(result.failed), 'error')
          }}
        />
      )}
      {open === 'remove' && (
        <ConfirmDialog
          title={`‘${folder.title}’ 폴더를 책장에서 뺄까요?`}
          body={
            count
              ? `안에 든 책 ${count}권도 함께 책장에서 뺍니다. 폴더와 그 안의 파일은 그대로 남습니다.`
              : '책장 목록에서만 뺍니다. 폴더는 그대로 남습니다.'
          }
          confirmLabel="책장에서 빼기"
          danger
          onCancel={() => setOpen(null)}
          onConfirm={remove}
        />
      )}
    </>
  )
}
