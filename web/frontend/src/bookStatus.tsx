import { pageUrl, type Book, type Job, type PageInfo, type Work } from './api'

/** 책장과 책 화면에서 쓰는 한 줄 상태. */
export function statusLine(book: Book, { job, queue, paused }: Work): { text: string; tone: '' | 'active' | 'attention' } {
  if (job && job.book_id === book.id && job.status === 'running') {
    if (job.stopping) return { text: '멈추는 중', tone: 'active' }
    if (job.stage === 'preparing') return { text: '준비하는 중', tone: 'active' }
    if (job.stage === 'typesetting')
      return { text: job.pages_total ? `${job.pages_done} / ${job.pages_total}쪽 쓰는 중` : '쓰는 중', tone: 'active' }
    if (job.stage === 'translating')
      return { text: job.mode === 'rebreak' ? '줄바꿈 다듬는 중' : '번역하는 중', tone: 'active' }
    return { text: '읽는 중', tone: 'active' }
  }
  const queuedAt = queue.findIndex((item) => item.book_id === book.id)
  if (queuedAt >= 0) {
    if (queue[queuedAt].mode === 'edited') return { text: '고친 쪽 대기 중', tone: '' }
    return { text: `${paused ? '대기열 멈춤' : '대기 중'} (${queuedAt + 1}번째)`, tone: '' }
  }
  if (book.edited_count) return { text: `고친 ${book.edited_count}쪽 반영 전`, tone: 'attention' }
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

/** 고친 대사가 아직 그림에 들어가지 않은 쪽인지. mine은 이 책의 작업 — 고친 뒤에 시작한 작업이 그 쪽을 새로 썼으면 들어간 것이다. */
export function awaitsRedraw(page: PageInfo, mine: Job | null): boolean {
  if (!page.edited_at) return false
  return !(mine && mine.started_at >= page.edited_at && mine.done_pages.some((done) => done.name === page.name))
}

/** 아직 완성하지 못한 쪽이 어디에서 멈춰 있는지 — 쪽 목록에 붙이는 짧은 말. */
export function unfinishedReason(page: PageInfo): string {
  if (page.failed_lines) return `대사 ${page.failed_lines}개 번역 못 함`
  return page.translated ? '글자 쓰기 전' : '번역 전'
}

/** 쪽 번호를 늘어놓은 말 — '3, 7쪽', 많으면 '3, 7, 8, 9, 12쪽 등 20쪽'. */
export function pageNumbers(numbers: number[]): string {
  return numbers.length > 5 ? `${numbers.slice(0, 5).join(', ')}쪽 등 ${numbers.length}쪽` : `${numbers.join(', ')}쪽`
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
