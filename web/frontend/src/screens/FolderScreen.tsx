import { useEffect, useRef, useState } from 'react'
import { AddMenu } from '../AddBooks'
import { api, post, put, type ShelfFolder } from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { ExportFolderDialog, NameDialog } from '../FolderDialogs'
import { FIND_FROM, FindBox, matches, NothingFound } from '../Find'
import { BookTile, finishedCount, groupFolders } from '../folders'
import { go, replaceRoute, useDocumentTitle } from '../hooks'
import { AlertIcon, ChevronLeft } from '../icons'
import { MoreMenu } from '../MoreMenu'
import { booksToDo, busyBooks, usePickBooks, useQueueBooks } from '../PickBooks'
import { Prose } from '../Prose'
import { QueuePanel } from '../QueuePanel'

type Open = null | 'rename' | 'retypeset' | 'export' | 'remove'

/** 책장 폴더 하나 — 그 안의 책들. 만화를 넣고, 책을 골라서 번역하거나 다른 폴더로 옮기고, 남은 책을 차례로 번역하거나 번역해 둔 책의
 * 글자를 한꺼번에 다시 쓴다. query가 있으면 이름이 맞는 책만 보인다. */
export function FolderScreen({ id, query }: { id: string; query: string }) {
  const { books, shelfFolders, booksLoaded, work, job, refreshBooks, toast } = useApp()
  const { queueing, queueBooks } = useQueueBooks()
  const [open, setOpen] = useState<Open>(null)
  const folder = groupFolders(books, shelfFolders).find((f) => f.id === id)
  const shown = (folder?.books ?? []).filter((book) => !query || matches(book.title, query))
  const find = (next: string) => replaceRoute(`folder/${id}${next ? `/find/${encodeURIComponent(next)}` : ''}`)
  const pick = usePickBooks(folder?.books ?? [], id, shown)
  const { picked } = pick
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
  const busyIds = busyBooks(work)
  const working = folder.books.some((book) => running && book.id === job.book_id)
  const todo = booksToDo(folder.books, work)
  // 글자만 다시 쓸 수 있는 책 — 저장된 번역이 있어야 한다
  const translated = folder.books.filter((book) => book.translated_count > 0 && book.status !== 'missing')
  const rewritable = translated.filter((book) => !busyIds.has(book.id))
  const finished = finishedCount(folder)
  const count = folder.books.length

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
              <span className="num active">{pick.line}</span>
            ) : (
              <>
                {count > 0 && <span className="num">{count}권</span>}
                {query && <span className="num active">‘{query}’ 찾음 {shown.length}권</span>}
                {count > 0 && <span className="num">{finished === count ? '모두 완료' : `${finished}권 완료`}</span>}
                {folder.old ? <span>아직 책장으로 옮기지 않은 책이 있습니다</span> : <span className="path">{folder.dir}</span>}
              </>
            )}
          </div>
        </div>
        {picked ? (
          pick.actions
        ) : (
          <div className="actions">
            <AddMenu className={`btn${count ? '' : ' primary'}`} />
            {count > 0 && (
              <button className="btn" {...pick.start}>
                책 고르기
              </button>
            )}
            {todo.length > 0 && (
              <button className="btn primary" onClick={() => queueBooks(todo, 'resume')} aria-disabled={queueing}>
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
          {(query || count >= FIND_FROM) && <FindBox label="이 폴더에서 책 이름 찾기" query={query} onQuery={find} />}
          {query && !shown.length && <NothingFound query={query} onClear={() => find('')} />}
          <div className="shelf">
            {shown.map((book) => (
              <BookTile
                key={book.id}
                book={book}
                work={work}
                onPick={picked ? () => pick.toggle(book.id) : undefined}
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

      {pick.dialog}
      {open === 'rename' && (
        <NameDialog title="폴더 이름 바꾸기" label="폴더 이름" initial={folder.title} confirmLabel="바꾸기" onCancel={() => setOpen(null)} onSubmit={rename} />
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
            queueBooks(rewritable, 'retypeset')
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
