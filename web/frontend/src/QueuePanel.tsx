import { useRef, useState } from 'react'
import { api, post, type QueueItem, type QueueMode, type Work } from './api'
import { useApp } from './App'
import { ConfirmDialog } from './ConfirmDialog'
import { AlertIcon, ChevronDown, ChevronUp, ToTopIcon } from './icons'

/** 대기열과 알림에서 할 일을 부르는 말. */
export const MODE_TEXT: Record<QueueMode, string> = {
  resume: '번역',
  fresh: '처음부터 다시 번역',
  retypeset: '글자만 다시 쓰기',
  rebreak: '줄바꿈 다듬기',
  edited: '고친 쪽만 다시 쓰기',
  retranslate: '번역만 다시 받기',
  reread: '글 찾기부터 다시',
}

/** 차례를 기다리는 책 — 순서를 바꾸고, 빼고, 멈춘 대기열을 계속한다. 끝내지 못하고 넘어간 책도 여기서 알린다.
 * 기다리는 책도 알릴 책도 없으면 아무것도 그리지 않는다. */
export function QueuePanel() {
  const { work, receive, fail } = useApp()
  const { queue, paused, skipped } = work
  const [busy, setBusy] = useState(false)
  const [clearing, setClearing] = useState(false)
  const root = useRef<HTMLElement>(null)
  if (!queue.length && !skipped.length) return null

  const books = new Set(queue.map((item) => item.book_id)).size // 한 책이 다른 일로 두 번 서 있을 수 있다
  // 답으로 받은 대기열을 바로 보인다 — 흘러오는 상태를 기다리지 않고
  const change = async (request: () => Promise<Work>) => {
    if (busy) return
    setBusy(true)
    try {
      receive(await request())
    } catch (e) {
      fail(e)
    } finally {
      setBusy(false)
      // 누른 단추가 목록에서 사라지면 키보드 초점을 대기열로 되돌린다
      requestAnimationFrame(() => document.activeElement === document.body && root.current?.focus())
    }
  }
  const move = (index: number, to: number) => {
    if (to < 0 || to >= queue.length || to === index) return
    const order = queue.map(({ book_id, mode }) => ({ book_id, mode }))
    order.splice(to, 0, ...order.splice(index, 1))
    change(() => post<Work>('/api/queue/order', { items: order }))
  }
  const drop = (item: QueueItem) => change(() => api<Work>(`/api/queue/${item.book_id}?mode=${item.mode}`, { method: 'DELETE' }))

  return (
    <section className="queue" aria-label="대기열" ref={root} tabIndex={-1}>
      {skipped.length > 0 && (
        <div className="notice warning" role="status">
          <AlertIcon />
          <ul className="grow">
            {skipped.map((item) => (
              <li key={item.book_id}>
                <a href={`#/book/${item.book_id}`}>{item.title}</a> — {item.message}
              </li>
            ))}
          </ul>
          <button className="btn small" onClick={() => change(() => api<Work>('/api/queue/skipped', { method: 'DELETE' }))}>
            확인
          </button>
        </div>
      )}
      {paused && (
        <div className="notice warning" role="status">
          <AlertIcon />
          <span className="grow">{paused}</span>
          <button className="btn small" onClick={() => change(() => post<Work>('/api/queue/resume'))} aria-disabled={busy}>
            대기열 계속하기
          </button>
        </div>
      )}
      {queue.length > 0 && (
        <>
          <div className="queue-head">
            <h2 className="num">대기열 {books}권</h2>
            <button className="btn small ghost" onClick={() => setClearing(true)}>
              비우기…
            </button>
          </div>
          <ol className="queue-list" tabIndex={queue.length > 6 ? 0 : undefined}>
            {queue.map((item, index) => (
              <li key={`${item.book_id}:${item.mode}`}>
                <span className="num">{index + 1}</span>
                <a href={`#/book/${item.book_id}`}>{item.title}</a>
                <span className="what">{MODE_TEXT[item.mode]}{item.pages.length > 0 && ` (${item.pages.length}쪽)`}</span>
                <span className="queue-actions">
                  <button className="btn small icon ghost" aria-label={`‘${item.title}’ 맨 앞으로`} title="맨 앞으로" onClick={() => move(index, 0)} aria-disabled={index === 0}>
                    <ToTopIcon />
                  </button>
                  <button className="btn small icon ghost" aria-label={`‘${item.title}’ 앞 순서로`} onClick={() => move(index, index - 1)} aria-disabled={index === 0}>
                    <ChevronUp />
                  </button>
                  <button className="btn small icon ghost" aria-label={`‘${item.title}’ 뒤 순서로`} onClick={() => move(index, index + 1)} aria-disabled={index === queue.length - 1}>
                    <ChevronDown />
                  </button>
                  <button className="btn small ghost" aria-label={`‘${item.title}’ 대기열에서 빼기`} onClick={() => drop(item)}>
                    빼기
                  </button>
                </span>
              </li>
            ))}
          </ol>
        </>
      )}
      {clearing && (
        <ConfirmDialog
          title="대기열을 비울까요?"
          body={`기다리는 책 ${books}권을 대기열에서 뺍니다. 책과 지금까지 만든 번역본은 그대로 남습니다.`}
          confirmLabel="대기열 비우기"
          onCancel={() => setClearing(false)}
          onConfirm={() => {
            setClearing(false)
            change(() => api<Work>('/api/queue', { method: 'DELETE' }))
          }}
        />
      )}
    </section>
  )
}
