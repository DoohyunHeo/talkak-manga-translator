import { useEffect, useRef, useState } from 'react'
import { isWholeBook, post, type Book, type Failed, type RunMode, type Work } from './api'
import { useApp } from './App'
import { ConfirmDialog } from './ConfirmDialog'
import { failedLine, MoveDialog } from './FolderDialogs'
import { byTitle } from './folders'
import { go } from './hooks'
import { MoreMenu } from './MoreMenu'

/** 여러 권을 한꺼번에 대기열에 세운다 — 지금 작업이 없으면 맨 앞 책을 바로 시작하고 그 책 화면으로 간다. 세우지 못했으면 false. */
export function useQueueBooks() {
  const { job, receive, toast, fail } = useApp()
  const [queueing, setQueueing] = useState(false)
  const running = job?.status === 'running'
  const queueBooks = async (list: Book[], mode: RunMode) => {
    if (queueing) return false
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
      return true
    } catch (e) {
      fail(e)
      return false
    } finally {
      setQueueing(false)
    }
  }
  return { queueing, queueBooks }
}

/** 지금 작업 중이거나 대기열에 있는 책 (고친 쪽만 다시 쓰는 일은 치지 않는다). */
export function busyBooks({ job, queue }: Work): Set<string> {
  const busy = new Set(queue.filter((item) => isWholeBook(item.mode)).map((item) => item.book_id))
  if (job?.status === 'running') busy.add(job.book_id)
  return busy
}

/** 번역할 것이 남은 책 — 원본을 찾지 못한 책과 이미 차례가 있는 책은 뺀다. */
export const booksToDo = (books: Book[], work: Work) => {
  const busy = busyBooks(work)
  return books.filter((book) => book.status !== 'done' && book.status !== 'missing' && !busy.has(book.id))
}

/** 글자만 다시 쓸 수 있는 책 — 저장된 번역이 있고, 아직 차례가 없어야 한다. */
export const booksToRewrite = (books: Book[], work: Work) => {
  const busy = busyBooks(work)
  return books.filter((book) => book.translated_count > 0 && book.status !== 'missing' && !busy.has(book.id))
}

/** 여러 권의 글자만 다시 쓸지 묻는 창. */
export function RewriteDialog({ count, onCancel, onConfirm }: { count: number; onCancel: () => void; onConfirm: () => void }) {
  const { job } = useApp()
  const running = job?.status === 'running'
  return (
    <ConfirmDialog
      title={`번역한 책 ${count}권의 글자를 다시 쓸까요?`}
      body={
        '저장된 번역을 지금 글꼴 설정으로 그림에 다시 씁니다. 번역은 바뀌지 않고 번역 AI에 요청하지 않습니다. 책을 한 권씩 차례로 하며, 도중에 멈출 수 있습니다.' +
        (running ? ` 지금 하는 ‘${job.title}’ 작업이 끝난 뒤에 시작합니다.` : '')
      }
      confirmLabel={running ? '대기열에 추가' : '글자만 다시 쓰기'}
      onCancel={onCancel}
      onConfirm={onConfirm}
    />
  )
}

/** 책 고르기 — 고른 책들을 한꺼번에 번역하거나, 글자만 다시 쓰거나, 다른 폴더로 옮기거나, 책장에서 뺀다. picked는 고르는 중이 아니면 null, actions는 고르는 동안
 * 머리에 놓을 단추들. shown은 지금 보이는 책 — 이름으로 찾는 동안에는 그 책들만 모두 선택한다. */
export function usePickBooks(books: Book[], fromId: string, shown = books) {
  const { work, toast, fail, refreshBooks } = useApp()
  const { queueing, queueBooks } = useQueueBooks()
  const [picked, setPicked] = useState<Set<string> | null>(null)
  const [open, setOpen] = useState<null | 'move' | 'rewrite' | 'remove'>(null)
  const [removing, setRemoving] = useState(false)
  const picking = picked !== null
  const startRef = useRef<HTMLButtonElement>(null)
  const cancelRef = useRef<HTMLButtonElement>(null)
  const wasPicking = useRef(false)
  // 누른 단추가 화면에서 바뀌므로 초점을 그 자리에 새로 놓인 단추로 옮긴다
  useEffect(() => {
    if (picking !== wasPicking.current) ((picking ? cancelRef : startRef).current ?? document.getElementById('main'))?.focus()
    wasPicking.current = picking
  }, [picking])
  // 고르는 동안 책장에서 빠진 책은 세지 않는다. 앞 권부터 번역하게 제목 차례로 놓는다
  const chosen = picked ? books.filter((book) => picked.has(book.id)).sort(byTitle) : []
  const todo = booksToDo(chosen, work)
  const rewritable = booksToRewrite(chosen, work)
  const all = shown.length > 0 && shown.every((book) => picked?.has(book.id))
  const toggle = (id: string) =>
    setPicked((before) => {
      const next = new Set(before)
      if (!next.delete(id)) next.add(id)
      return next
    })
  const toggleAll = () =>
    setPicked((before) => {
      const next = new Set(before)
      for (const { id } of shown) all ? next.delete(id) : next.add(id)
      return next
    })
  const remove = async () => {
    setOpen(null)
    setRemoving(true)
    try {
      const { removed, failed } = await post<{ removed: string[]; failed: Failed }>('/api/books/remove', { book_ids: chosen.map((book) => book.id) })
      await refreshBooks()
      if (removed.length) toast(`${removed.length}권을 책장에서 뺐습니다. 번역본은 휴지통에서 되돌릴 수 있습니다.`)
      if (failed.length) toast(failedLine(failed, '빼지'), 'error')
      else setPicked(null) // 빼지 못한 책은 고른 채로 둔다
    } catch (e) {
      fail(e)
      refreshBooks().catch(() => undefined) // 일부는 이미 빠졌을 수 있다
    } finally {
      setRemoving(false)
    }
  }
  const actions = (
    <div className="actions">
      <button className="btn" ref={cancelRef} onClick={() => setPicked(null)}>
        취소
      </button>
      <button className="btn" onClick={toggleAll} disabled={!shown.length}>
        {all ? '모두 선택 해제' : '모두 선택'}
      </button>
      <button className="btn" onClick={() => setOpen('move')} disabled={!chosen.length || removing}>
        {fromId ? '다른 폴더로 옮기기…' : '폴더로 옮기기…'}
      </button>
      <button
        className="btn primary"
        onClick={async () => {
          if (await queueBooks(todo, 'resume')) setPicked(null) // 세우지 못했으면 고른 것을 그대로 둔다
        }}
        disabled={!todo.length || removing}
        aria-disabled={queueing}
        title={chosen.length && !todo.length ? '이미 번역했거나 대기열에 있는 책입니다' : undefined}
      >
        {queueing && <span className="spinner" aria-hidden="true" />}
        {todo.length ? `${todo.length}권 ` : ''}
        {work.job?.status === 'running' ? '대기열에 추가' : '번역 시작'}
      </button>
      <MoreMenu label="고른 책으로 할 다른 일" busy={!chosen.length || queueing || removing}>
        <button
          role="menuitem"
          onClick={() => setOpen('rewrite')}
          disabled={!rewritable.length}
          title={rewritable.length ? undefined : '아직 번역하지 않았거나 이미 대기열에 있는 책입니다'}
        >
          글자만 다시 쓰기…
        </button>
        <button role="menuitem" className="danger" onClick={() => setOpen('remove')}>
          책장에서 빼기…
        </button>
      </MoreMenu>
    </div>
  )
  const dialog = open === 'move' ? (
    <MoveDialog
      bookIds={chosen.map((book) => book.id)}
      fromId={fromId}
      title={`책 ${chosen.length}권을 어느 폴더로 옮길까요?`}
      onCancel={() => setOpen(null)}
      onMoved={(where, moved, failed) => {
        setOpen(null)
        setPicked(null)
        toast(`${moved.length}권을 ${where} 옮겼습니다.`)
        if (failed.length) toast(failedLine(failed, '옮기지'), 'error')
      }}
    />
  ) : open === 'rewrite' ? (
    <RewriteDialog
      count={rewritable.length}
      onCancel={() => setOpen(null)}
      onConfirm={async () => {
        setOpen(null)
        if (await queueBooks(rewritable, 'retypeset')) setPicked(null)
      }}
    />
  ) : open === 'remove' ? (
    <ConfirmDialog
      title={`고른 책 ${chosen.length}권을 책장에서 뺄까요?`}
      body="번역본을 Windows 휴지통으로 보냅니다. 원본은 그대로 둡니다."
      confirmLabel="휴지통으로 보내기"
      danger
      onCancel={() => setOpen(null)}
      onConfirm={remove}
    />
  ) : null
  return {
    picked,
    /** '책 고르기' 단추에 붙일 것 */
    start: { ref: startRef, onClick: () => setPicked(new Set<string>()) },
    toggle,
    actions,
    dialog,
    line: removing ? '휴지통으로 보내는 중…' : chosen.length ? `${chosen.length}권 고름` : '책을 고르세요',
  }
}
