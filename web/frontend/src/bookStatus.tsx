import { pageUrl, type Book, type Job } from './api'

/** 책장과 책 화면에서 쓰는 한 줄 상태. */
export function statusLine(book: Book, job: Job | null): { text: string; tone: '' | 'active' | 'attention' } {
  if (job && job.book_id === book.id && job.status === 'running') {
    if (job.stopping) return { text: '멈추는 중', tone: 'active' }
    if (job.stage === 'preparing') return { text: '준비하는 중', tone: 'active' }
    if (job.stage === 'typesetting')
      return { text: job.pages_total ? `${job.pages_done} / ${job.pages_total}쪽 쓰는 중` : '쓰는 중', tone: 'active' }
    if (job.stage === 'translating')
      return { text: job.mode === 'rebreak' ? '줄바꿈 다듬는 중' : '번역하는 중', tone: 'active' }
    return { text: '읽는 중', tone: 'active' }
  }
  const queuedAt = job?.status === 'running' ? (job.queue ?? []).findIndex((item) => item.book_id === book.id) : -1
  if (queuedAt >= 0) return { text: `차례 기다리는 중 (${queuedAt + 1}번째)`, tone: '' }
  switch (book.status) {
    case 'done':
      return { text: `${book.page_count}쪽 완료`, tone: '' }
    case 'needs_retry':
      return { text: `번역 못 한 대사 ${book.failed_lines}개`, tone: 'attention' }
    case 'partial':
      return { text: `${book.typeset_count} / ${book.page_count}쪽`, tone: '' }
    case 'missing':
      return { text: '원고 폴더를 찾지 못했습니다', tone: 'attention' }
    default:
      return { text: `시작 전 (${book.page_count}쪽)`, tone: '' }
  }
}

/** 표지에 그릴 쓴 쪽 비율(0~1) — 번역 중이거나 덜 끝난 책만, 다 끝났거나 시작 전이면 null. */
export function bookProgress(book: Book, job: Job | null): number | null {
  if (job && job.book_id === book.id && job.status === 'running') {
    if (job.stage === 'typesetting' && job.pages_total) return job.pages_done / job.pages_total
    return book.page_count ? book.typeset_count / book.page_count : 0
  }
  if (book.status === 'partial' && book.page_count) return book.typeset_count / book.page_count
  return null
}

export function Cover({ book, width = 120 }: { book: Book; width?: number }) {
  if (!book.cover) return null
  const kind = book.typeset_count > 0 ? 'translated' : 'original'
  // 표지 쪽을 다시 쓰면 주소의 버전이 바뀌어 새 그림을 받는다
  return <img src={pageUrl(book.id, book.cover, kind, width, book.cover_version ?? book.typeset_count)} alt="" loading="lazy" />
}
