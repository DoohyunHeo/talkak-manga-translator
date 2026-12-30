import { useEffect, useRef, useState } from 'react'
import { isWholeBook, post, type Book, type RunMode, type Work } from './api'
import { useApp } from './App'
import { failedLine, MoveDialog } from './FolderDialogs'
import { byTitle } from './folders'
import { go } from './hooks'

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

/** 책 고르기 — 고른 책들을 한꺼번에 번역하거나 다른 폴더로 옮긴다. picked는 고르는 중이 아니면 null, actions는 고르는 동안
 * 머리에 놓을 단추들. shown은 지금 보이는 책 — 이름으로 찾는 동안에는 그 책들만 모두 선택한다. */
export function usePickBooks(books: Book[], fromId: string, shown = books) {
  const { work, toast } = useApp()
  const { queueing, queueBooks } = useQueueBooks()
  const [picked, setPicked] = useState<Set<string> | null>(null)
  const [moving, setMoving] = useState(false)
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
  const actions = (
    <div className="actions">
      <button className="btn" ref={cancelRef} onClick={() => setPicked(null)}>
        취소
      </button>
      <button className="btn" onClick={toggleAll} disabled={!shown.length}>
        {all ? '모두 선택 해제' : '모두 선택'}
      </button>
      <button className="btn" onClick={() => setMoving(true)} disabled={!chosen.length}>
        {fromId ? '다른 폴더로 옮기기…' : '폴더로 옮기기…'}
      </button>
      <button
        className="btn primary"
        onClick={async () => {
          if (await queueBooks(todo, 'resume')) setPicked(null) // 세우지 못했으면 고른 것을 그대로 둔다
        }}
        disabled={!todo.length}
        aria-disabled={queueing}
        title={chosen.length && !todo.length ? '이미 번역했거나 대기열에 있는 책입니다' : undefined}
      >
        {queueing && <span className="spinner" aria-hidden="true" />}
        {todo.length ? `${todo.length}권 ` : ''}
        {work.job?.status === 'running' ? '대기열에 추가' : '번역 시작'}
      </button>
    </div>
  )
  const dialog = moving && (
    <MoveDialog
      bookIds={chosen.map((book) => book.id)}
      fromId={fromId}
      title={`책 ${chosen.length}권을 어느 폴더로 옮길까요?`}
      onCancel={() => setMoving(false)}
      onMoved={(where, moved, failed) => {
        setMoving(false)
        setPicked(null)
        toast(`${moved.length}권을 ${where} 옮겼습니다.`)
        if (failed.length) toast(failedLine(failed, '옮기지'), 'error')
      }}
    />
  )
  return {
    picked,
    /** '책 고르기' 단추에 붙일 것 */
    start: { ref: startRef, onClick: () => setPicked(new Set<string>()) },
    toggle,
    actions,
    dialog,
    line: chosen.length ? `${chosen.length}권 고름` : '책을 고르세요',
  }
}
