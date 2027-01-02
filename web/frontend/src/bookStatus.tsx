import { isPageMode, pageUrl, type Book, type Job, type PageInfo, type Work } from './api'
import { onRadioKey } from './hooks'

/** 책장과 책 화면에서 쓰는 한 줄 상태. */
export function statusLine(book: Book, { job, queue, paused }: Work): { text: string; tone: '' | 'active' | 'attention' } {
  if (job && job.book_id === book.id && job.status === 'running') {
    if (job.stopping) return { text: '멈추는 중', tone: 'active' }
    if (job.stage === 'preparing') return { text: '준비하는 중', tone: 'active' }
    if (job.stage === 'typesetting')
      return { text: job.pages_total ? `${job.pages_done} / ${job.pages_total}쪽 쓰는 중` : '쓰는 중', tone: 'active' }
    if (job.stage === 'translating')
      return { text: isPageMode(job.mode) ? `${job.pages.length}쪽 다시 번역하는 중` : job.mode === 'rebreak' ? '줄바꿈 다듬는 중' : '번역하는 중', tone: 'active' }
    return { text: isPageMode(job.mode) ? `${job.pages.length}쪽 다시 읽는 중` : '읽는 중', tone: 'active' }
  }
  const queuedAt = queue.findIndex((item) => item.book_id === book.id)
  if (queuedAt >= 0) {
    const { mode, pages, held } = queue[queuedAt]
    const stopped = paused && held // 멈춰 둔 동안에도 차례가 오는 작업은 멈춘 것이 아니다
    const halted = stopped ? ' (대기열 멈춤)' : ''
    if (mode === 'edited') return { text: `고친 쪽 대기 중${halted}`, tone: '' }
    if (isPageMode(mode)) return { text: `${pages.length}쪽 ${mode === 'reread' ? '다시 읽기' : '다시 번역'} 대기 중${halted}`, tone: '' }
    return { text: `${stopped ? '대기열 멈춤' : '대기 중'} (${queuedAt + 1}번째)`, tone: '' }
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
      return { text: '원본을 찾지 못했습니다', tone: 'attention' }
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

/** 쪽 목록에서 골라 보는 쪽 — 빈 값이면 모두. */
export type PageFilter = '' | 'failed' | 'edited'
const FILTERS: { id: PageFilter; label: string }[] = [
  { id: '', label: '모든 쪽' },
  { id: 'failed', label: '완성하지 못한 쪽' },
  { id: 'edited', label: '고침 반영 전' },
]
export const filterLabel = (id: PageFilter) => FILTERS.find((filter) => filter.id === id)!.label

/** 주소에 적힌 말을 골라 보기로 — 모르는 말이면 모두. */
export const pageFilter = (text: string | undefined): PageFilter => FILTERS.find((filter) => filter.id === text)?.id ?? ''

/** 골라 보기마다 맞는 쪽 번호(0부터). fresh는 이번 작업에서 새로 쓴 쪽. 번역하는 동안에는 곧 채워질 쪽을 세지 않고, 번역을 받지 못한
 * 대사가 남은 쪽만 완성하지 못한 쪽으로 본다. */
export function filterPages(book: Book, mine: Job | null, fresh: Map<string, number>): Record<Exclude<PageFilter, ''>, number[]> {
  const working = mine?.status === 'running' ? mine : null
  const settled = book.status !== 'new' && !(working && !working.pages.length) // 책 전체를 번역하는 동안은 아직 차례가 오지 않은 쪽일 수 있다
  const pick = (test: (page: PageInfo) => boolean) => (book.pages ?? []).flatMap((page, index) => (test(page) ? [index] : []))
  return {
    failed: pick((page) => !page.typeset && !fresh.has(page.name) && (settled || page.failed_lines > 0)),
    edited: pick((page) => awaitsRedraw(page, mine) && !working?.pages.includes(page.name)), // 지금 다시 쓰는 쪽은 뺀다
  }
}

/** 쪽 골라 보기 단추 — 걸리는 쪽이 하나도 없으면 두지 않는다. */
export function PageFilters(props: { found: ReturnType<typeof filterPages>; total: number; value: PageFilter; onChange: (value: PageFilter) => void }) {
  const { found, total, value, onChange } = props
  const shown = FILTERS.filter(({ id }) => !id || id === value || found[id].length)
  if (shown.length < 2) return null
  const choose = (id: PageFilter, button: HTMLElement) => {
    onChange(id)
    // 마지막으로 걸린 쪽까지 끝나 단추 줄이 사라지면 초점을 쪽(읽는 중)이나 본문으로 옮긴다
    if (!id && shown.every((filter) => !filter.id || !found[filter.id].length))
      (button.closest('.reader')?.querySelector<HTMLElement>('.stage-view') ?? document.getElementById('main'))?.focus({ preventScroll: true })
  }
  return (
    <div className="page-filters" role="radiogroup" aria-label="쪽 골라 보기" onKeyDown={onRadioKey}>
      {shown.map(({ id, label }) => (
        <button key={id} type="button" role="radio" aria-checked={value === id} onClick={(e) => choose(id, e.currentTarget)}>
          {label} <span className="num">{id ? found[id].length : total}</span>
        </button>
      ))}
    </div>
  )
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
