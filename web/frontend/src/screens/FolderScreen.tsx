import { useEffect, useRef, useState } from 'react'
import { AddMenu } from '../AddBooks'
import { api, post, put, type Book, type RunMode, type ShelfFolder, type Work } from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { ExportFolderDialog, failedLine, MoveDialog, NameDialog } from '../FolderDialogs'
import { BookTile, finishedCount, groupFolders } from '../folders'
import { go, replaceRoute, useDocumentTitle } from '../hooks'
import { AlertIcon, ChevronLeft } from '../icons'
import { MoreMenu } from '../MoreMenu'
import { Prose } from '../Prose'
import { QueuePanel } from '../QueuePanel'

type Open = null | 'rename' | 'move' | 'retypeset' | 'export' | 'remove'

/** 책장 폴더 하나 — 그 안의 책들. 만화를 넣고, 책을 골라서 다른 폴더로 옮기고, 남은 책을 차례로 번역하거나 번역해 둔 책의
 * 글자를 한꺼번에 다시 쓴다. */
export function FolderScreen({ id }: { id: string }) {
  const { books, shelfFolders, booksLoaded, work, job, receive, refreshBooks, toast, fail } = useApp()
  const [queueing, setQueueing] = useState(false)
  const [open, setOpen] = useState<Open>(null)
  // 옮길 책을 고르는 중이면 고른 책들, 아니면 null
  const [picked, setPicked] = useState<Set<string> | null>(null)
  const folder = groupFolders(books, shelfFolders).find((f) => f.id === id)
  const gone = booksLoaded && !folder
  useDocumentTitle(folder?.title ?? (gone ? '폴더를 찾지 못했습니다' : ''))

  // 보고 있던 폴더가 책장에서 사라지면(책을 모두 옮겼거나 뺌) 책장으로. 처음부터 없는 주소면 아래에서 알린다
  const seen = useRef(false)
  const renaming = useRef(false) // 이름을 바꾸면 폴더 번호도 바뀐다 — 새 번호의 주소로 옮겨 가는 동안
  if (folder) seen.current = true
  useEffect(() => {
    if (gone && seen.current && !renaming.current) go('')
  }, [gone])
  if (!folder) {
    return gone && !seen.current ? (
      <>
        <a className="crumb" href="#/">
          <ChevronLeft />
          책장
        </a>
        <div className="notice error" role="alert">
          <AlertIcon />
          <span className="grow">책장에 없는 폴더입니다. 이름을 바꿨거나 책장에서 뺀 폴더일 수 있습니다.</span>
          <a className="btn small" href="#/">
            책장으로
          </a>
        </div>
      </>
    ) : null
  }

  const running = job?.status === 'running'
  const busyIds = new Set(work.queue.filter((item) => item.mode !== 'edited').map((item) => item.book_id))
  if (running) busyIds.add(job.book_id)
  const working = folder.books.some((book) => running && book.id === job.book_id)
  const todo = folder.books.filter((book) => book.status !== 'done' && book.status !== 'missing' && !busyIds.has(book.id))
  // 글자만 다시 쓸 수 있는 책 — 저장된 번역이 있어야 한다
  const translated = folder.books.filter((book) => book.translated_count > 0 && book.status !== 'missing')
  const rewritable = translated.filter((book) => !busyIds.has(book.id))
  const finished = finishedCount(folder)
  const count = folder.books.length
  // 고르는 동안 책장에서 빠진 책은 세지 않는다
  const pickedIds = picked ? folder.books.filter((book) => picked.has(book.id)).map((book) => book.id) : []

  const queueAll = async (list: Book[], mode: RunMode) => {
    if (queueing) return
    setQueueing(true)
    try {
      const result = await post<Work & { added: number; missing: string[] }>('/api/queue', {
        book_ids: list.map((book) => book.id),
        mode,
      })
      receive(result)
      if (result.missing.length) toast(`원본을 찾지 못한 책은 뺐습니다: ${result.missing.join(', ')}`, 'error')
      toast(
        !result.added
          ? '새로 추가한 책이 없습니다. 이미 작업 중이거나 대기 중입니다.'
          : running
            ? `${result.added}권을 대기열에 추가했습니다.`
            : mode === 'retypeset'
              ? `${result.added}권의 글자를 차례로 다시 씁니다.`
              : `${result.added}권을 차례로 번역합니다.`,
      )
      if (!running && result.job?.status === 'running') go(`book/${result.job.book_id}`)
    } catch (e) {
      fail(e)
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

  const rename = async (name: string) => {
    renaming.current = true
    try {
      const renamed = await put<ShelfFolder>(`/api/folders/${folder.id}/title`, { title: name })
      await refreshBooks()
      setOpen(null)
      if (renamed.id !== folder.id) replaceRoute(`folder/${renamed.id}`)
    } catch (e) {
      renaming.current = false
      throw e
    }
  }

  const remove = async () => {
    setOpen(null)
    try {
      await api(`/api/folders/${folder.id}`, { method: 'DELETE' })
      await refreshBooks()
      toast(`‘${folder.title}’ 폴더를 책장에서 뺐습니다.${folder.old ? '' : ' 휴지통에서 되돌릴 수 있습니다.'}`)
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
                {folder.old ? <span>아직 책장으로 옮기지 않은 책이 있습니다</span> : <span className="path">{folder.dir}</span>}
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
            <AddMenu className={`btn${count ? '' : ' primary'}`} />
            {count > 0 && (
              <button className="btn" onClick={() => setPicked(new Set())}>
                책 옮기기
              </button>
            )}
            {todo.length > 0 && (
              <button className="btn primary" onClick={() => queueAll(todo, 'resume')} aria-disabled={queueing}>
                {queueing && <span className="spinner" aria-hidden="true" />}
                {running ? `${todo.length}권 대기열에 추가` : `남은 ${todo.length}권 번역 시작`}
              </button>
            )}
            <MoreMenu>
              {translated.length > 0 && (
                <button
                  role="menuitem"
                  onClick={() => setOpen('retypeset')}
                  disabled={!rewritable.length || queueing}
                  title={rewritable.length ? undefined : '번역한 책이 모두 작업 중이거나 대기열에 있습니다'}
                >
                  모두 글자만 다시 쓰기…
                </button>
              )}
              {folder.books.some((book) => book.complete) && (
                <button role="menuitem" onClick={() => setOpen('export')}>
                  번역본 내보내기(CBZ, ZIP)…
                </button>
              )}
              {!folder.old && (
                <button role="menuitem" onClick={() => setOpen('rename')} disabled={working} title={working ? '작업 중인 책이 있습니다' : undefined}>
                  폴더 이름 바꾸기…
                </button>
              )}
              {!folder.old && (
                <button role="menuitem" onClick={openInExplorer}>
                  탐색기에서 폴더 열기
                </button>
              )}
              <button role="menuitem" className="danger" onClick={() => setOpen('remove')} disabled={working} title={working ? '작업 중인 책이 있습니다' : undefined}>
                책장에서 빼기…
              </button>
            </MoreMenu>
          </div>
        )}
      </header>

      <QueuePanel />

      {count ? (
        <section aria-label="책 목록">
          <div className="shelf">
            {folder.books.map((book) => (
              <BookTile
                key={book.id}
                book={book}
                work={work}
                onPick={picked ? () => togglePick(book.id) : undefined}
                picked={picked?.has(book.id)}
              />
            ))}
          </div>
        </section>
      ) : (
        <section className="empty-folder" aria-label="책 목록">
          <p>
            <Prose>아직 책이 없습니다. ‘만화 넣기’로 만화 폴더나 압축 파일(zip, cbz)을 고르거나 이 화면에 끌어다 놓으세요. 원본은 지금 자리에 그대로 둡니다.</Prose>
          </p>
        </section>
      )}

      {open === 'rename' && (
        <NameDialog title="폴더 이름 바꾸기" label="폴더 이름" initial={folder.title} confirmLabel="바꾸기" onCancel={() => setOpen(null)} onSubmit={rename} />
      )}
      {open === 'move' && (
        <MoveDialog
          bookIds={pickedIds}
          fromId={folder.id}
          title={`책 ${pickedIds.length}권을 어느 폴더로 옮길까요?`}
          onCancel={() => setOpen(null)}
          onMoved={(where, moved, failed) => {
            setOpen(null)
            setPicked(null)
            toast(`${moved.length}권을 ${where} 옮겼습니다.`)
            if (failed.length) toast(failedLine(failed, '옮기지'), 'error')
          }}
        />
      )}
      {open === 'export' && (
        <ExportFolderDialog
          folder={folder}
          onCancel={() => setOpen(null)}
          onStarted={() => {
            setOpen(null)
            toast('내려받기를 시작했습니다. 다 받으면 브라우저의 다운로드 목록에서 열 수 있습니다.')
          }}
        />
      )}
      {open === 'retypeset' && (
        <ConfirmDialog
          title={`번역한 책 ${rewritable.length}권의 글자를 다시 쓸까요?`}
          body={
            '저장된 번역을 지금 글꼴 설정으로 그림에 다시 씁니다. 번역은 바뀌지 않고 번역 AI에 요청하지 않습니다. 책을 한 권씩 차례로 하며, 도중에 멈출 수 있습니다.' +
            (running ? ` 지금 하는 ‘${job.title}’ 작업이 끝난 뒤에 시작합니다.` : '')
          }
          confirmLabel={running ? '대기열에 추가' : '글자만 다시 쓰기'}
          onCancel={() => setOpen(null)}
          onConfirm={() => {
            setOpen(null)
            queueAll(rewritable, 'retypeset')
          }}
        />
      )}
      {open === 'remove' && (
        <ConfirmDialog
          title={`‘${folder.title}’ 폴더를 책장에서 뺄까요?`}
          body={
            count
              ? `안에 든 번역본 ${count}권을 Windows 휴지통으로 보냅니다. 원본은 그대로 둡니다.`
              : '빈 폴더를 Windows 휴지통으로 보냅니다.'
          }
          confirmLabel="휴지통으로 보내기"
          danger
          onCancel={() => setOpen(null)}
          onConfirm={remove}
        />
      )}
    </>
  )
}
