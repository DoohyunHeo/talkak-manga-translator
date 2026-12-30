import { useState } from 'react'
import { AddMenu } from '../AddBooks'
import { useApp } from '../App'
import { NewFolderDialog } from '../FolderDialogs'
import { FIND_FROM, FindBox, findOnShelf, NothingFound, type Found } from '../Find'
import { BookTile, FolderTile, shelfItems } from '../folders'
import { go, replaceRoute, useDocumentTitle } from '../hooks'
import { CarryDialog, MoveOldBooks, useOldLibrary } from '../OldLibrary'
import { usePickBooks } from '../PickBooks'
import { Prose } from '../Prose'
import { QueuePanel } from '../QueuePanel'

/** 책장 — 폴더와 폴더에 넣지 않은 책을 최근에 연 것부터 놓는다. query가 있으면 이름이 맞는 것만. */
export function Home({ query }: { query: string }) {
  const { books, shelfFolders, work } = useApp()
  const { status, setStatus } = useOldLibrary()
  const [open, setOpen] = useState<null | 'folder' | 'carry'>(null)
  const items = shelfItems(books, shelfFolders)
  const loose = items.flatMap((item) => item.book ?? []) // 폴더에 넣지 않은 책 — 여기서 골라 번역하거나 폴더로 옮긴다
  const find = (next: string) => replaceRoute(next ? `find/${encodeURIComponent(next)}` : '')
  const found: Found[] = query ? findOnShelf(items, query) : items
  const pick = usePickBooks(loose, '', query ? loose.filter((book) => found.some((item) => item.book === book)) : loose)
  const picking = pick.picked !== null && loose.length > 0
  useDocumentTitle(items.length ? '책장' : '')

  const dialogs = (
    <>
      {open === 'folder' && (
        <NewFolderDialog
          onCancel={() => setOpen(null)}
          onCreated={(folder) => {
            // 만든 폴더 안으로 바로 들어간다 — 거기서 만화를 넣는다
            setOpen(null)
            go(`folder/${folder.id}`)
          }}
        />
      )}
      {open === 'carry' && (
        <CarryDialog
          onCancel={() => setOpen(null)}
          onStarted={(started) => {
            setOpen(null)
            setStatus(started)
          }}
        />
      )}
    </>
  )

  // 처음: 안내와 단추, 그 아래 아직 아무것도 없는 책장 (점선 안에 옅은 망점만)
  if (!items.length) {
    return (
      <>
        <section className="welcome" aria-labelledby="welcome-title">
          <h1 id="welcome-title">번역할 만화를 넣으세요</h1>
          <p><Prose>
            만화 그림 파일(jpg, png, webp)이 든 폴더나 압축 파일(zip, cbz)을 고르거나 이 화면에 끌어다 놓으세요. 권마다 나뉘어 있으면
            작품 폴더를 통째로 넣어도 됩니다. 원본은 지금 자리에 그대로 두고, 번역본은 딸깍 폴더 안의 ‘책장’에 따로 저장합니다.
          </Prose></p>
          <div className="row"><AddMenu /></div>
          <p>
            <button className="link" onClick={() => setOpen('carry')}>
              이전 딸깍 폴더에서 가져오기…
            </button>
          </p>
        </section>
        <div className="blank-shelf" aria-hidden="true">
          {[0, 1, 2, 3, 4, 5].map((slot) => (
            <div key={slot} className="slot" />
          ))}
        </div>
        {dialogs}
      </>
    )
  }

  const folders = items.filter((item) => item.folder).length
  // 고르는 동안에는 고를 수 있는 책만 보인다
  const shown = picking ? found.filter((item) => item.book && !item.place) : found
  const count = query ? `‘${query}’ 찾음 ${shown.length}개` : folders ? `폴더 ${folders}개, ${books.length}권` : `${books.length}권`
  return (
    <>
      <header className="shelf-head">
        <div className="titles">
          <h1 className="page-title">책장</h1>
          <p className="num" aria-live="polite">{picking ? pick.line : count}</p>
        </div>
        {picking ? (
          pick.actions
        ) : (
          <div className="actions">
            {loose.length > 0 && (
              <button className="btn" {...pick.start}>
                책 고르기
              </button>
            )}
            <button className="btn" onClick={() => setOpen('folder')}>
              새 폴더…
            </button>
            <AddMenu />
          </div>
        )}
      </header>
      <MoveOldBooks status={status} onStatus={setStatus} />
      <QueuePanel />
      <section aria-label="책 목록">
        {(query || books.length >= FIND_FROM) && <FindBox label="책이나 폴더 이름 찾기" query={query} onQuery={find} />}
        {query && !shown.length && <NothingFound query={query} hidden={found.length} onClear={() => find('')} />}
        <div className="shelf folders">
          {shown.map((item) =>
            item.book ? (
              <BookTile
                key={item.book.id}
                book={item.book}
                work={work}
                onPick={picking ? () => pick.toggle(item.book.id) : undefined}
                picked={pick.picked?.has(item.book.id)}
                place={item.place}
              />
            ) : (
              <FolderTile key={item.folder.id} folder={item.folder} work={work} />
            ),
          )}
        </div>
      </section>
      {dialogs}
      {pick.dialog}
    </>
  )
}
