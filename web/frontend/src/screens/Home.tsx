import { useState } from 'react'
import { useApp } from '../App'
import { NewFolderDialog } from '../FolderDialogs'
import { BookTile, FolderTile, shelfItems } from '../folders'
import { go, useDocumentTitle } from '../hooks'
import { PlusIcon } from '../icons'
import { CarryDialog, MoveOldBooks, useOldLibrary } from '../OldLibrary'
import { Prose } from '../Prose'
import { QueuePanel } from '../QueuePanel'

/** 책장 — 폴더와 폴더에 넣지 않은 책을 최근에 연 것부터 놓는다. */
export function Home() {
  const { books, shelfFolders, work, adding, addBooks } = useApp()
  const { status, setStatus } = useOldLibrary()
  const [open, setOpen] = useState<null | 'folder' | 'carry'>(null)
  const items = shelfItems(books, shelfFolders)
  useDocumentTitle(items.length ? '책장' : '')

  const addButton = (
    <button className="btn primary" onClick={addBooks} aria-disabled={adding}>
      {adding ? <span className="spinner" aria-hidden="true" /> : <PlusIcon />}
      만화 넣기
    </button>
  )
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
            만화 그림 파일(jpg, png, webp)이 든 폴더를 고르거나 이 화면에 끌어다 놓으세요. 권마다 폴더가 나뉘어 있으면 작품 폴더를
            통째로 넣어도 됩니다. 압축 파일(zip, cbz)은 먼저 압축을 풀어야 합니다. 원본은 지금 자리에 그대로 두고, 번역본은 딸깍 폴더
            안의 ‘책장’에 따로 저장합니다.
          </Prose></p>
          <div className="row">{addButton}</div>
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
  return (
    <>
      <header className="shelf-head">
        <div className="titles">
          <h1 className="page-title">책장</h1>
          <p className="num">{folders ? `폴더 ${folders}개, ${books.length}권` : `${books.length}권`}</p>
        </div>
        <div className="actions">
          <button className="btn" onClick={() => setOpen('folder')}>
            새 폴더…
          </button>
          {addButton}
        </div>
      </header>
      <MoveOldBooks status={status} onStatus={setStatus} />
      <QueuePanel />
      <section aria-label="책 목록">
        <div className="shelf folders">
          {items.map((item) =>
            item.folder ? (
              <FolderTile key={item.folder.id} folder={item.folder} work={work} />
            ) : (
              <BookTile key={item.book.id} book={item.book} work={work} />
            ),
          )}
        </div>
      </section>
      {dialogs}
    </>
  )
}
