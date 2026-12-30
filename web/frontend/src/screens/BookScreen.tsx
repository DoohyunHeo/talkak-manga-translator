import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { api, downloadExport, isPageMode, isWholeBook, pageUrl, post, put, type Book, type ExportFormat, type Job, type RunMode, type Work } from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { failedLine, MoveDialog, NameDialog, PickFolderDialog } from '../FolderDialogs'
import { MoreMenu } from '../MoreMenu'
import { Prose } from '../Prose'
import { formatDuration, go, replaceRoute, useDocumentTitle, useNow } from '../hooks'
import { awaitsRedraw, filterPages, pageNumbers, PageFilters, statusLine, unfinishedReason, type PageFilter } from '../bookStatus'
import { nextVolume } from '../folders'
import { AlertIcon, CheckIcon, ChevronLeft, FolderIcon, PauseIcon, PlayIcon, ReadIcon } from '../icons'
import { stoppingLine, translationLeft } from '../jobText'
import { MODE_TEXT, QueuePanel } from '../QueuePanel'
import { Reader } from './Reader'

type Open = null | 'fresh' | 'remove' | 'rename' | 'move' | 'relink' | ExportFormat
type StopRequest = { startedAt: number; accepted: boolean }
type StopPhase = 'requesting' | 'stopping' | null

/** page: 주소에 적힌 크게 보는 쪽 (1부터, 없으면 null). only: 골라 보는 쪽. resume: 읽던 쪽(없으면 읽을 수 있는 첫 쪽)을 찾아 바로 연다. */
export function BookScreen({ id, page, only, resume }: { id: string; page: number | null; only: PageFilter; resume: boolean }) {
  const { work, job, books, shelfFolders, receive, toast, fail, refreshBooks } = useApp()
  const [book, setBook] = useState<Book | null>(null)
  const [error, setError] = useState('')
  const [open, setOpen] = useState<Open>(null)
  const [starting, setStarting] = useState(false)
  const startInFlight = useRef(false)
  const stopInFlight = useRef<StopRequest | null>(null)
  const [stopRequest, setStopRequest] = useState<StopRequest | null>(null)

  // 크게 보는 쪽은 주소에 둔다 — 새로 고침·뒤로 가기에도 같은 쪽이 열린다. 쪽을 넘길 때는 기록을 늘리지 않고,
  // 이 화면에서 연 쪽 보기를 닫을 때는 뒤로 가서 책 화면 기록이 겹치지 않게 한다
  const openedHere = useRef<PageFilter | null>(null) // 이 화면의 목록에서 쪽을 열었으면 그때 골라 보던 것
  const view = (index: number) => {
    openedHere.current = only
    go(`book/${id}/page/${index + 1}`)
  }
  const pagePath = (index: number, filter = only) => `book/${id}/page/${index + 1}${filter ? `/${filter}` : ''}`
  const listPath = (filter = only) => `book/${id}${filter ? `/only/${filter}` : ''}`
  const turn = (index: number) => replaceRoute(pagePath(index))
  const closingTo = useRef<PageFilter | null>(null) // 크게 보기를 닫고 돌아갈 목록의 골라 보기
  const closeView = () => {
    const from = openedHere.current
    closingTo.current = only
    openedHere.current = null
    if (from === null) return replaceRoute(listPath())
    // 크게 보는 동안 골라 보기를 바꿨으면 돌아간 목록도 그대로 맞춘다
    if (from !== only) window.addEventListener('hashchange', () => replaceRoute(listPath()), { once: true })
    window.history.back()
  }

  const requestId = useRef(0)
  const [loading, setLoading] = useState(false)
  const load = useCallback(async () => {
    const request = ++requestId.current
    setLoading(true)
    try {
      const latest = await api<Book>(`/api/books/${id}`)
      if (request !== requestId.current) return
      setBook(latest)
      setError('')
    } catch (e) {
      if (request === requestId.current) setError((e as Error).message)
    } finally {
      if (request === requestId.current) setLoading(false)
    }
  }, [id])

  useEffect(() => {
    // 처음 열 때는 아래 mineKey 효과에서 읽고, 여기서는 탐색기에서 돌아올 때만 다시 읽는다
    const onFocus = () => document.visibilityState === 'visible' && load()
    window.addEventListener('focus', onFocus)
    document.addEventListener('visibilitychange', onFocus)
    return () => {
      ++requestId.current
      window.removeEventListener('focus', onFocus)
      document.removeEventListener('visibilitychange', onFocus)
    }
  }, [load])

  const mine = job && job.book_id === id ? job : null
  const running = mine?.status === 'running'
  const startedAt = mine?.started_at
  const stopConfirmed = running && !!mine?.stopping
  const matchingStop = running && stopRequest?.startedAt === startedAt ? stopRequest : null
  const stopPhase: StopPhase = stopConfirmed || matchingStop?.accepted ? 'stopping' : matchingStop ? 'requesting' : null
  useEffect(() => {
    const request = stopInFlight.current
    if (request && (!running || stopConfirmed || request.startedAt !== startedAt)) {
      stopInFlight.current = null
      setStopRequest(null)
    }
  }, [running, stopConfirmed, startedAt])
  const otherRunning = job && job.status === 'running' && job.book_id !== id
  const { queue, paused } = work
  const queuedAt = queue.findIndex((item) => item.book_id === id && isWholeBook(item.mode)) // 차례를 기다리는 책이면 몇 번째인지 (0부터)
  const booksAhead = new Set(queue.slice(0, Math.max(0, queuedAt)).map((item) => item.book_id)).size // 앞서 기다리는 책 수
  const queuedEdits = queue.some((item) => item.book_id === id && item.mode === 'edited') // 고친 쪽만 다시 쓰려고 기다리는 중
  const queuedPages = queue.filter((item) => item.book_id === id).reduce((count, item) => count + item.pages.length, 0) // 다시 번역하려고 기다리는 쪽
  const nextBooks = !paused && queue.some((item) => item.mode !== 'edited') // 지금 작업이 끝나면 다음 책을 시작한다

  // 이 책의 작업이 시작·끝나면 책 상태를 다시 읽는다. 차례를 기다리던 다음 책이 곧바로 시작되면 이 책이 끝났다는
  // 알림 없이 작업이 다음 책으로 넘어가므로, 작업이 이 책을 떠날 때도 다시 읽는다 (이 책의 다음 작업으로 넘어갈 때도). 다시 쓰는
  // 작업은 쓰기 직전에 완성한 쪽의 기록을 비우므로 단계가 바뀔 때도 읽는다
  const mineKey = mine ? `${mine.started_at}:${mine.status}:${mine.stage}` : ''
  useEffect(() => {
    load()
  }, [mineKey, load])

  // 이번 작업에서 새로 끝난 쪽 → 그림을 새로 불러올 버전. 한 쪽을 두 번 쓰면(의심 대사 확인 답으로 다시 쓴 쪽) 뒤의 것이
  // 남는다 — 같은 1초 안에 두 번 써도 버전이 달라지게 1/1000초까지 둔다
  const fresh = useMemo(() => new Map((mine?.done_pages ?? []).map((p) => [p.name, Math.round(p.at * 1000) / 1000])), [mine?.done_pages])

  // 읽던 쪽을 적어 둔다 — 빠르게 넘기는 동안은 기다렸다가 멈춘 쪽만. 못 적어도 읽는 데는 지장이 없어 알리지 않는다
  const [readHere, setReadHere] = useState<string | null>(null) // 이 화면에서 마지막으로 본 쪽
  const readTimer = useRef(0)
  const viewingName = page !== null ? book?.pages?.[page - 1]?.name : undefined
  useEffect(() => {
    if (!viewingName) return
    setReadHere(viewingName)
    window.clearTimeout(readTimer.current)
    readTimer.current = window.setTimeout(() => put(`/api/books/${id}/reading`, { page: viewingName }).catch(() => {}), 300)
  }, [id, viewingName])

  const isTypeset = (name: string, typeset: boolean) => typeset || fresh.has(name)
  const firstReady = book?.pages?.findIndex((p) => isTypeset(p.name, p.typeset)) ?? -1 // 읽을 수 있는 첫 쪽
  // 이어 읽을 쪽 — 끝까지 읽은 책은 처음부터 다시 읽는다
  const lastRead = book?.pages?.findIndex((p) => p.name === (readHere ?? book.last_read)) ?? -1
  const resumeAt = lastRead > firstReady && lastRead < (book?.pages?.length ?? 0) - 1 ? lastRead : -1
  const readFrom = firstReady < 0 ? -1 : Math.max(resumeAt, firstReady)
  const loaded = book !== null
  useEffect(() => {
    if (resume && loaded) replaceRoute(readFrom < 0 ? `book/${id}` : `book/${id}/page/${readFrom + 1}`)
  }, [resume, loaded, readFrom, id])

  const pageCount = book?.pages?.length ?? 0
  const viewing = page !== null && page >= 1 && page <= pageCount ? page - 1 : null
  useDocumentTitle(viewing === null ? (book?.title ?? '') : null) // 쪽을 크게 보는 동안에는 그 화면이 쪽 번호까지 적는다

  const bookHeader = useRef<HTMLElement>(null)
  const [readerNoticeTarget, setReaderNoticeTarget] = useState<HTMLElement | null>(null)
  useEffect(() => {
    // 읽기 화면은 초점을 안에 가두므로, 다시 시도 단추를 그 화면 안에 넣는다 읽기 컴포넌트는 그대로 둔다.
    setReaderNoticeTarget(
      error && viewing !== null
        ? bookHeader.current?.parentElement?.querySelector<HTMLElement>(':scope > .reader[role="dialog"]') ?? null
        : null,
    )
  }, [error, viewing])

  // 읽기를 닫으면 마지막으로 본 쪽 타일로 초점과 화면을 옮긴다 — 읽는 동안 넘긴 만큼 목록도 따라간다
  const lastViewed = useRef<number | null>(null)
  useEffect(() => {
    if (viewing !== null) {
      lastViewed.current = viewing
      return
    }
    if (lastViewed.current === null) return
    if (closingTo.current !== null && closingTo.current !== only) return // 목록의 골라 보기를 맞춘 다음에
    closingTo.current = null
    // 골라 보는 동안 그 쪽이 목록에서 빠졌으면 골라 보기 단추로
    const tile =
      document.querySelector<HTMLElement>(`.page-tile[data-index="${lastViewed.current}"]`) ??
      document.querySelector<HTMLElement>('.page-filters [aria-checked="true"]')
    lastViewed.current = null
    tile?.focus({ preventScroll: true })
    tile?.scrollIntoView({ block: 'center' })
  }, [viewing, only])

  if (!book && error) {
    return (
      <div className="notice error" role="alert">
        <AlertIcon />
        <span className="grow">{error}</span>
        <button className="btn small" onClick={load} disabled={loading}>
          다시 시도
        </button>
        <button className="btn small" onClick={() => go('')}>
          책장으로
        </button>
      </div>
    )
  }
  // 바로 읽기로 들어온 책은 읽기 화면의 어두운 바탕에서 기다린다 — 다음 권으로 넘어갈 때 밝은 화면이 번쩍이지 않게
  if (!book || resume) {
    return page !== null || resume ? (
      <div className="reader loading" role="status">불러오는 중…</div>
    ) : (
      <p style={{ color: 'var(--tone)' }}>불러오는 중…</p>
    )
  }

  const pages = book.pages ?? []
  const found = filterPages(book, mine, fresh)
  const next = nextVolume(books, book)
  const editedCount = pages.filter((p) => awaitsRedraw(p, mine)).length // 고친 대사가 아직 그림에 들어가지 않은 쪽
  // 번역을 받지 못한 대사 때문에 완성하지 못한 쪽 번호 — 방금 끝난 작업이 이미 알렸거나 다시 요청하려고 기다리는 중이면 비운다
  const told = mine && !mine.pages.length && (running || mine.status === 'incomplete')
  const failedPages = told || (queuedAt >= 0 && !paused) || book.status === 'missing' ? [] : unansweredPages(book)
  // 번역을 받은 쪽부터 쓰는 동안(남은 번역이 있을 때)은 아직 안 쓴 첫 쪽이 번역을 기다리는 쪽일 수 있어 표시하지 않는다
  const currentIndex =
    running && mine?.stage === 'typesetting' && !translationLeft(mine)
      ? pages.findIndex((p) => !isTypeset(p.name, p.typeset))
      : -1

  const startRequest = async (request: () => Promise<void>) => {
    if (startInFlight.current) return
    startInFlight.current = true
    setStarting(true)
    try {
      await request()
    } catch (e) {
      fail(e)
    } finally {
      startInFlight.current = false
      setStarting(false)
    }
  }

  const start = (mode: RunMode) =>
    startRequest(async () => {
      await post(`/api/books/${id}/run`, { mode })
      refreshBooks()
    })

  // next면 이 책만 멈추고 대기열의 다음 책으로, pause면 대기열도 멈춘다
  const stop = async (then: 'next' | 'pause') => {
    if (!mine || !running || stopConfirmed || stopInFlight.current?.startedAt === mine.started_at) return
    const request: StopRequest = { startedAt: mine.started_at, accepted: false }
    stopInFlight.current = request
    setStopRequest(request)
    try {
      const result = await post<{ ok: boolean }>('/api/job/stop', { then })
      if (result?.ok === true && stopInFlight.current === request) {
        const accepted = { ...request, accepted: true }
        stopInFlight.current = accepted
        setStopRequest(accepted)
      }
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      if (stopInFlight.current === request) {
        stopInFlight.current = null
        setStopRequest(null)
      }
    }
  }

  // 다른 책을 작업하는 동안에는 이 책을 차례에 세운다 — 앞 책이 끝나면 저절로 시작한다
  const enqueue = (mode: RunMode) =>
    startRequest(async () => {
      const result = await post<Work & { added: number }>('/api/queue', { book_ids: [id], mode })
      receive(result)
      toast(result.added ? `대기열에 추가했습니다 (${MODE_TEXT[mode]}). 앞 책이 끝나면 자동으로 시작합니다.` : '이미 대기열에 있는 책입니다.')
    })
  const run = (mode: RunMode) => (otherRunning ? enqueue(mode) : start(mode))

  const redrawEdited = () =>
    startRequest(async () => {
      receive(await post<Work>('/api/queue', { book_ids: [id], mode: 'edited' }))
    })

  const dequeue = async () => {
    try {
      receive(await api<Work>(`/api/queue/${id}?mode=${queue[queuedAt].mode}`, { method: 'DELETE' }))
      toast('대기를 취소했습니다.')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  const openFolder = async (which: 'output' | 'input') => {
    try {
      await post(`/api/books/${id}/open`, { which })
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  // 덜 끝났거나 고친 대사가 아직 그림에 들어가지 않은 책은 무엇이 담기는지 먼저 알린다
  const exportsAll = book.complete && !editedCount && !running
  const readyCount = pages.filter((p) => isTypeset(p.name, p.typeset)).length // 번역하는 동안에는 지금까지 완성한 쪽
  const exportAs = async (format: ExportFormat) => {
    if (exportsAll) return download(format)
    await load() // 다시 쓰는 중이면 지금 무엇이 담기는지
    setOpen(format)
  }
  const download = (format: ExportFormat) => {
    setOpen(null)
    downloadExport(`books/${id}`, format)
    toast('내려받기를 시작했습니다. 다 받으면 브라우저의 다운로드 목록에서 열 수 있습니다.')
  }

  const remove = async () => {
    setOpen(null)
    try {
      await api(`/api/books/${id}`, { method: 'DELETE' })
      await refreshBooks()
      toast('책장에서 뺐습니다. 번역본은 휴지통에서 되돌릴 수 있습니다.')
      // 책장 폴더는 비어도 남는다. 아직 옮기지 않은 예전 책의 폴더는 마지막 책을 빼면 사라진다
      const stays = shelfFolders.some(
        (folder) => folder.id === book.folder_id && (!folder.old || books.some((other) => other.id !== id && other.folder_id === folder.id)),
      )
      go(stays ? `folder/${book.folder_id}` : '')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  // 이미 차례를 기다리는 책은 다른 일로 한 번 더 세우지 않는다 (멈춘 대기열이면 바로 시작할 수 있다)
  const waitingTurn = queuedAt >= 0 && (!!otherRunning || !paused)
  const rerun = { disabled: waitingTurn || starting, title: waitingTurn ? '이미 대기열에 있는 책입니다' : undefined }

  let primary = null
  if (running) {
    primary = (
      <>
        {nextBooks && !stopPhase && (
          <button className="btn" onClick={() => stop('next')}>
            이 책만 멈추고 다음 책으로
          </button>
        )}
        <button className="btn" onClick={() => stop('pause')} disabled={stopPhase !== null}>
          {stopPhase ? <span className="spinner" aria-hidden="true" /> : <PauseIcon />}
          {stopPhase === 'stopping' ? '멈추는 중…' : stopPhase === 'requesting' ? '멈추기 요청 중…' : nextBooks ? '모두 멈추기' : '멈추기'}
        </button>
      </>
    )
  } else if (waitingTurn) {
    primary = (
      <button className="btn" onClick={dequeue}>
        대기 취소
      </button>
    )
  } else if (book.status !== 'done' && book.status !== 'missing') {
    const label = otherRunning ? '대기열에 추가' : book.status === 'new' ? '번역 시작' : '이어서 번역'
    primary = (
      <button className="btn primary" onClick={() => run('resume')} disabled={starting}>
        {starting ? <span className="spinner" aria-hidden="true" /> : <PlayIcon />}
        {label}
      </button>
    )
  }

  const rename = async (name: string) => {
    setBook(await put<Book>(`/api/books/${id}/title`, { title: name }))
    setOpen(null)
    refreshBooks()
  }

  const relink = async ([path]: string[]) => {
    const { linked_beside: beside, ...latest } = await put<Book & { linked_beside: number }>(`/api/books/${id}/source`, { path })
    setBook(latest)
    setOpen(null)
    toast(`원본을 다시 연결했습니다. ${beside ? `원본이 같은 폴더에 있던 다른 ${beside}권도 함께 연결했습니다.` : '이어서 번역하고 고칠 수 있습니다.'}`)
    refreshBooks()
  }

  // 제목 아래 한 줄: 쪽 수, 지금 상태, 원본의 위치
  const line = statusLine(book, work)
  const state =
    running || queuedAt >= 0 || queuedPages > 0 || (book.status !== 'done' && book.status !== 'new')
      ? line
      : { text: book.status === 'done' ? '번역 완료' : '시작 전', tone: '' }

  const refreshNotice = error ? (
    <div className="notice warning" role="status" style={{ flexShrink: 0, flexWrap: 'wrap' }}>
      <AlertIcon />
      <span className="grow" style={{ minWidth: 0, maxHeight: '5em', overflowY: 'auto', overflowWrap: 'anywhere' }}>
        책 정보를 새로 받지 못했습니다. 기존 화면을 유지합니다. {error}
      </span>
      <button className="btn small" onClick={load} disabled={loading}>
        다시 시도
      </button>
    </div>
  ) : null

  return (
    <>
      <header className="book-head" ref={bookHeader}>
        <div className="titles">
          <a className="crumb" href={book.folder_id ? `#/folder/${book.folder_id}` : '#/'}>
            <ChevronLeft />
            {book.folder_id ? book.folder_title : '책장'}
          </a>
          <h1>{book.title}</h1>
          <div className="facts">
            <span className="num">{book.page_count}쪽</span>
            {book.status !== 'missing' && <span className={`num ${state.tone}`}>{state.text}</span>}
            {book.status !== 'missing' && <span className="path">원본: {book.input_dir}</span>}
          </div>
        </div>
        <div className="actions">
          {readyCount > 0 && (
            <button className="btn" onClick={() => openFolder('output')}>
              <FolderIcon />
              번역본 폴더 열기
            </button>
          )}
          {/* 완성된 쪽이 하나라도 있으면 언제든 읽을 수 있다 — 더 할 일이 없는 책에서는 기본 단추 */}
          {firstReady >= 0 && (
            <button className={`btn num${primary ? '' : ' primary'}`} onClick={() => view(readFrom)}>
              <ReadIcon />
              {resumeAt < 0 ? '읽기' : `${resumeAt + 1}쪽부터 이어 읽기`}
            </button>
          )}
          {primary}
          <MoreMenu>
            {resumeAt >= 0 && (
              <button role="menuitem" onClick={() => view(firstReady)}>
                처음부터 읽기
              </button>
            )}
            {readyCount > 0 && (
              <>
                <button role="menuitem" onClick={() => exportAs('cbz')}>
                  {`CBZ로 내보내기${exportsAll ? '' : '…'}`}
                </button>
                <button role="menuitem" onClick={() => exportAs('zip')}>
                  {`ZIP으로 내보내기${exportsAll ? '' : '…'}`}
                </button>
              </>
            )}
            {!running && book.translated_count > 0 && (
              <button role="menuitem" onClick={() => run('retypeset')} {...rerun}>
                글자만 다시 쓰기 (번역은 그대로)
              </button>
            )}
            {!running && book.translated_count > 0 && (
              <button role="menuitem" onClick={() => run('rebreak')} {...rerun}>
                줄바꿈 다듬기 (번역 AI에 요청)
              </button>
            )}
            {!running && book.status !== 'new' && (
              <button role="menuitem" onClick={() => setOpen('fresh')} {...rerun}>
                처음부터 다시 번역…
              </button>
            )}
            {book.status !== 'missing' && (
              <button role="menuitem" onClick={() => openFolder('input')}>
                {book.archived ? '원본 파일 위치 열기' : '원본 폴더 열기'}
              </button>
            )}
            {!running && (
              <button role="menuitem" onClick={() => setOpen('relink')}>
                원본 위치 다시 지정…
              </button>
            )}
            {!running && !book.old && (
              <button role="menuitem" onClick={() => setOpen('rename')}>
                책 이름 바꾸기…
              </button>
            )}
            {!running && (
              <button role="menuitem" onClick={() => setOpen('move')}>
                다른 폴더로 옮기기…
              </button>
            )}
            {!running && (
              <button role="menuitem" className="danger" onClick={() => setOpen('remove')}>
                책장에서 빼기…
              </button>
            )}
          </MoreMenu>
        </div>
      </header>

      {viewing === null ? refreshNotice : readerNoticeTarget && refreshNotice && createPortal(refreshNotice, readerNoticeTarget)}

      {book.status === 'missing' && (
        <div className="notice error" role="alert">
          <AlertIcon />
          <span className="grow">
            <Prose>
              원본을 찾지 못했습니다.
              {book.input_dir && <span className="sentence path">{book.input_dir}</span>}
              {`${firstReady >= 0 ? '번역본은 그대로 읽을 수 있습니다. ' : ''}이어서 번역하거나 고치려면 원본의 위치를 다시 지정하세요.`}
            </Prose>
          </span>
          <button className="btn small" onClick={() => setOpen('relink')}>
            원본 위치 다시 지정…
          </button>
        </div>
      )}
      {book.absent_count > 0 && book.status !== 'missing' && (
        <div className="notice warning" role="status">
          <AlertIcon />
          <span className="grow">
            <Prose>{`번역해 둔 ${book.absent_count}쪽의 그림이 원본에서 없어져 그 쪽은 보이지 않습니다. 번역본은 지우지 않았습니다. 그림을 원래 이름으로 되돌려 놓으면 다시 보입니다.`}</Prose>
          </span>
        </div>
      )}
      {failedPages.length > 0 && (
        <div className="notice warning" role="status">
          <AlertIcon />
          <span className="grow">
            번역을 받지 못한 대사가 {book.failed_lines}개 있어 {pageNumbers(failedPages)}을 완성하지 못했습니다. ‘
            {otherRunning ? '대기열에 추가' : '이어서 번역'}’ 버튼을 누르면 그 대사만 다시 요청합니다. 그래도 받지 못하면 번역을 직접 입력할 수 있습니다.
          </span>
          <FillLink book={book} pages={failedPages} onFill={() => { openedHere.current = only }} />
        </div>
      )}
      {editedCount > 0 && !running && book.status !== 'missing' && (
        <div className="notice warning" role="status">
          <AlertIcon />
          <span className="grow">
            {queuedEdits && otherRunning
              ? `고친 대사를 저장했습니다. ‘${job.title}’ 작업이 끝나면 고친 ${editedCount}쪽을 다시 씁니다.`
              : queuedAt >= 0 && !paused
                ? `고친 대사가 아직 그림에 들어가지 않은 쪽이 ${editedCount}쪽 있습니다. 이 책의 차례가 오면 함께 다시 씁니다.`
                : `고친 대사가 아직 그림에 들어가지 않은 쪽이 ${editedCount}쪽 있습니다.`}
          </span>
          {!(queuedEdits && otherRunning) && (queuedAt < 0 || paused) && (
            <button className="btn small" onClick={redrawEdited} disabled={starting}>
              고친 쪽 다시 쓰기
            </button>
          )}
        </div>
      )}
      {otherRunning && !queuedEdits && !(queuedAt >= 0 && paused) && (
        <div className="notice info">
          <AlertIcon />
          <span className="grow">
            {queuedAt >= 0
              ? `대기 중입니다 (${queuedAt + 1}번째). ‘${job?.title}’ 작업${booksAhead ? `과 앞서 대기 중인 ${booksAhead}권` : ''}이 끝나면 자동으로 시작합니다.`
              : `지금은 ‘${job?.title}’ 작업 중입니다. 작업은 한 번에 한 권씩 합니다.${
                  book.status !== 'done' && book.status !== 'missing' ? ' ‘대기열에 추가’를 누르면 그 책이 끝난 뒤 자동으로 시작합니다.' : ''
                }`}{' '}
            <a className="link" href={`#/book/${job?.book_id}`}>
              그 책 보기
            </a>
          </span>
        </div>
      )}

      {mine && <ProgressPanel job={mine} book={book} stopPhase={stopPhase} onFill={() => { openedHere.current = only }} />}
      {(running || queuedAt >= 0 || queuedPages > 0) && <QueuePanel />}

      <section aria-label="쪽 목록">
        <PageFilters found={found} total={pages.length} value={only} onChange={(filter) => replaceRoute(listPath(filter))} />
        {only && !found[only].length && (
          <p className="none-left">
            {only === 'failed' && running && !mine.pages.length ? '번역하는 중입니다. 끝난 뒤에도 완성하지 못한 쪽이 있으면 여기에 보입니다.' : '남은 쪽이 없습니다.'}
          </p>
        )}
        <div className="page-grid">
          {pages.map((page, index) => {
            if (only && !found[only].includes(index)) return null
            const typeset = isTypeset(page.name, page.typeset)
            const version = fresh.get(page.name) ?? page.version
            const current = index === currentIndex
            const waits = awaitsRedraw(page, mine)
            // 덜 끝난 책에서 이 쪽이 왜 비었는지 — 번역하는 동안에는 곧 채워지므로 적지 않는다
            const reason = typeset || running || book.status === 'new' ? '' : unfinishedReason(page)
            const caption = current ? `${index + 1}쪽 쓰는 중` : waits ? `${index + 1} 고침 반영 전` : `${index + 1}`
            return (
              <a
                key={page.name}
                className={`page-tile${current ? ' current' : ''}${typeset ? '' : ' pending'}`}
                data-index={index}
                href={`#/${pagePath(index)}`}
                onClick={() => {
                  openedHere.current = only
                }}
                aria-label={`${index + 1}쪽 ${typeset ? '번역본' : '원본'} 크게 보기${waits ? ' (고친 대사 반영 전)' : reason ? ` (${reason})` : ''}`}
              >
                <div className="sheet">
                  <img
                    key={typeset ? `t${version}` : 'o'}
                    className={running && Date.now() / 1000 - (fresh.get(page.name) ?? 0) < 10 ? 'fresh' : undefined}
                    src={pageUrl(book.id, page.name, typeset ? 'translated' : 'original', 320, typeset ? version : 0)}
                    alt=""
                    loading="lazy"
                    decoding="async"
                  />
                  {!typeset && <div className="veil" />}
                </div>
                <span className="caption num">
                  {caption}
                  {reason && <span className={page.failed_lines ? 'why attention' : 'why'}>{reason}</span>}
                </span>
              </a>
            )
          })}
        </div>
      </section>

      {viewing !== null && (
        <Reader
          book={book}
          index={viewing}
          fresh={fresh}
          only={only}
          found={found}
          onOnly={(filter) => replaceRoute(pagePath(viewing, filter))}
          next={next && {
            title: next.title,
            readable: next.typeset_count > 0,
            open: () => go(`book/${next.id}${next.typeset_count > 0 ? '/read' : ''}`),
          }}
          onIndex={turn}
          onRefresh={load}
          onClose={closeView}
        />
      )}

      {open === 'move' && (
        <MoveDialog
          bookIds={[id]}
          fromId={book.folder_id}
          title="이 책을 어느 폴더로 옮길까요?"
          onCancel={() => setOpen(null)}
          onMoved={(where, _, failed) => {
            setOpen(null)
            toast(`책을 ${where} 옮겼습니다.`)
            if (failed.length) toast(failedLine(failed, '옮기지'), 'error')
            load()
          }}
        />
      )}
      {open === 'rename' && (
        <NameDialog title="책 이름 바꾸기" label="책 이름" initial={book.title} confirmLabel="바꾸기" onCancel={() => setOpen(null)} onSubmit={rename} />
      )}
      {open === 'relink' && (
        <PickFolderDialog
          title="원본 위치 다시 지정"
          pickTitle="원본 폴더 고르기"
          archiveTitle="원본 압축 파일 고르기"
          archiveFirst={book.archived}
          onCancel={() => setOpen(null)}
          onPicked={relink}
        >
          <p>
            <Prose>이 책을 번역할 때 쓴 원본 그림이 든 폴더나 압축 파일(zip, cbz)을 고르세요. 파일 이름과 그림이 그때와 같은지 확인한 뒤에 연결합니다.</Prose>
          </p>
          {book.input_dir && <span className="made-path">전에 있던 곳: {book.input_dir}</span>}
        </PickFolderDialog>
      )}
      {open === 'fresh' && (
        <ConfirmDialog
          title="처음부터 다시 번역할까요?"
          body={
            '지금 번역문은 번역본 폴더에 날짜를 붙여 백업합니다. 완성된 그림은 백업하지 않고 새 그림으로 바꿉니다. 번역을 하나도 받지 못하면 지금 번역본을 그대로 둡니다. 글자 찾기부터 번역까지 다시 합니다. 번역 요청을 다시 보내므로 시간이 걸립니다.' +
            (otherRunning ? ` 지금 하는 ‘${job.title}’ 작업이 끝난 뒤에 시작합니다.` : '')
          }
          confirmLabel={otherRunning ? '대기열에 추가' : '처음부터 다시 번역'}
          onCancel={() => setOpen(null)}
          onConfirm={() => {
            setOpen(null)
            run('fresh')
          }}
        />
      )}
      {(open === 'cbz' || open === 'zip') && (
        <ConfirmDialog
          title={readyCount < pages.length ? `완성한 ${readyCount}쪽만 내보낼까요?` : editedCount > 0 && !running ? '고친 대사를 반영하기 전입니다' : '지금 그림으로 내보낼까요?'}
          body={[
            readyCount < pages.length && `전체 ${book.page_count}쪽 가운데 완성한 쪽만 담습니다. 모두 담으려면 번역을 끝낸 뒤에 내보내세요.`,
            running && readyCount === pages.length && '이 책을 다시 쓰는 중이라, 아직 다시 쓰지 않은 쪽은 전 그림으로 담깁니다.',
            editedCount > 0 && `고친 대사가 아직 그림에 들어가지 않은 ${editedCount}쪽은 고치기 전 그림으로 담깁니다.`,
          ].filter(Boolean).join(' ')}
          confirmLabel={open === 'cbz' ? 'CBZ로 내보내기' : 'ZIP으로 내보내기'}
          onCancel={() => setOpen(null)}
          onConfirm={() => download(open)}
        />
      )}
      {open === 'remove' && (
        <ConfirmDialog
          title="책장에서 뺄까요?"
          body="번역본을 Windows 휴지통으로 보냅니다. 원본은 그대로 둡니다. 휴지통에서 되돌리면 책장에 다시 나타납니다."
          confirmLabel="휴지통으로 보내기"
          danger
          onCancel={() => setOpen(null)}
          onConfirm={remove}
        />
      )}
    </>
  )
}

function ProgressPanel({ job, book, stopPhase, onFill }: { job: Job; book: Book; stopPhase?: StopPhase; onFill: () => void }) {
  const running = job.status === 'running'
  const stoppingText = job.stopping || stopPhase === 'stopping' ? '멈추는 중입니다'
    : stopPhase === 'requesting' ? '멈추기 요청 중입니다' : null
  const stopTitle = stoppingText ? (job.stopping || stopPhase === 'stopping' ? '멈추는 중' : '요청 중') : null
  const now = useNow(running && !stoppingText)
  const retypeset = job.mode === 'retypeset'
  const rebreak = job.mode === 'rebreak' // 줄바꿈 다듬기 — 읽기 없이 묻기와 다시 쓰기 두 단계
  const unread = rebreak || job.mode === 'retranslate' // 읽기 단계가 없는 작업
  const order = ['reading', 'translating', 'typesetting']
  const firstStage = unread ? 'translating' : 'reading'
  const stageIndex = running ? Math.max(0, order.indexOf(job.stage === 'preparing' ? firstStage : job.stage)) : 3

  if (!running) return <ResultNotice job={job} book={book} onFill={onFill} />
  // 서버 알림 사이에도 시간이 흐르게 — 마지막 알림을 받은 뒤 지난 시간을 더한다
  const drift = Math.max(0, (now - (job.received_at ?? now)) / 1000)
  const elapsed = job.elapsed_sec + drift
  const stageElapsed = job.stage_elapsed_sec + drift
  const eta = job.eta_sec !== null ? Math.max(0, job.eta_sec - drift) : null

  // 쪽을 읽는 동안에도 읽은 묶음부터 뒤에서 번역한다 — 그때는 '읽기'와 '번역'이 함께 도는 중
  const dl = job.stage === 'preparing' ? job.download : null // 처음 한 번 모델 파일을 받는 중
  const hasPageTotal = Number.isFinite(job.pages_total) && job.pages_total > 0
  const hasDownloadTotal = !!dl && Number.isFinite(dl.total) && dl.total > 0
  const pageCountText = hasPageTotal ? `${job.pages_done} / ${job.pages_total}쪽` : '전체 쪽 수 확인 중'
  const tr = job.translation
  const translatingAlongside = job.stage === 'reading' && !!tr && tr.total > 0
  const left = translationLeft(job)
  // 번역을 받은 쪽부터 쓰는 동안에도 남은 번역이 뒤에서 돈다 — 그때는 '번역'과 '지우고 쓰기'가 함께 도는 중
  const typesettingAlongside = job.stage === 'typesetting' && !retypeset && !rebreak && !!left
  const translateSub =
    job.stage === 'translating'
      ? left
        ? `남은 ${left}묶음 (${formatDuration(stageElapsed)}째)`
        : left === 0
          ? '마무리하는 중'
          : `응답을 기다리는 중 (${formatDuration(stageElapsed)}째)`
      : tr && tr.total
        ? `받은 묶음 ${tr.done} / ${tr.total}`
        : ''
  const steps = retypeset
    ? [{ key: 'typesetting', title: '글자만 다시 쓰기', sub: pageCountText }]
    : rebreak
      ? [
          { key: 'translating', title: '줄바꿈 위치 묻기', sub: translateSub || '응답을 기다리는 중' },
          { key: 'typesetting', title: '글자 다시 쓰기', sub: pageCountText },
        ]
      : [
          {
            key: 'reading',
            title: '읽기',
            sub: job.stage === 'preparing'
              ? dl
                ? hasDownloadTotal ? `모델 파일 받는 중 (${dl.index}/${dl.count})` : '모델 파일 크기 확인 중'
                : '모델 준비 중'
              : `${job.substage || '글자 찾기'}${job.batches > 1 ? ` (묶음 ${job.batch}/${job.batches})` : ''}`,
          },
          { key: 'translating', title: '번역', sub: translateSub },
          { key: 'typesetting', title: '지우고 쓰기', sub: pageCountText },
        ].slice(unread ? 1 : 0)

  const typesetting = job.stage === 'typesetting'
  const ratio = typesetting ? hasPageTotal ? job.pages_done / job.pages_total : null
    : dl && hasDownloadTotal ? dl.done / dl.total : null
  const percent = !stoppingText && ratio !== null && Number.isFinite(ratio)
    ? Math.round(Math.min(1, Math.max(0, ratio)) * 100) : null
  const unknownTotal = (typesetting && !hasPageTotal) || (!!dl && !hasDownloadTotal)
  const hint = rebreak
    ? typesetting
      ? '받은 줄바꿈 위치에 맞춰 쪽마다 글자를 다시 씁니다. 끝난 쪽은 아래에서 바로 볼 수 있습니다.'
      : '번역문에서 줄을 바꾸기 좋은 위치를 번역 AI에 물어보고 있습니다. 번역은 바뀌지 않습니다.'
    : job.stage === 'preparing'
      ? dl
        ? '모델 파일은 처음 한 번만 내려받습니다. data/models 폴더에 저장해 두고 다음부터는 그대로 씁니다.'
        : '모델을 준비하고 있습니다. 처음 한 번은 필요한 파일을 내려받느라 시간이 걸릴 수 있습니다.'
      : job.stage === 'translating'
        ? tr && tr.total
          ? '쪽은 다 읽었습니다. 남은 번역을 받는 대로 지우고 쓰기로 넘어갑니다.'
          : '번역 결과를 기다리고 있습니다. 보통 1~2분 걸립니다.'
        : translatingAlongside
          ? '읽은 쪽부터 바로 번역을 요청하고, 그동안 다음 쪽을 읽습니다.'
          : typesettingAlongside
            ? '번역을 받은 쪽부터 지우고 씁니다. 남은 번역을 받는 대로 이어서 씁니다.'
          : typesetting
          ? retypeset
            ? '저장된 번역으로 쪽마다 글자를 다시 씁니다. 끝난 쪽은 아래에서 바로 볼 수 있습니다.'
            : job.pages_skipped
              ? `전에 끝낸 ${job.pages_skipped}쪽은 그대로 두고 남은 쪽을 씁니다. 끝난 쪽은 아래에서 바로 볼 수 있습니다.`
              : '쪽마다 원래 글자를 지우고 한국어를 씁니다. 끝난 쪽은 아래에서 바로 볼 수 있습니다.'
          : '말풍선과 글자를 찾고 일본어를 읽고 있습니다.'

  // 가장 큰 숫자: 쓰는 동안은 남은 시간, 그 전에는 걸린 시간
  const remaining = !stoppingText && typesetting && hasPageTotal ? eta : null

  return (
    <section className="progress" aria-label="진행 상황">
      <div className="eta">
        <span>{stoppingText ? '작업 상태' : remaining !== null ? '남은 시간' : '걸린 시간'}</span>
        <strong className="num">{stopTitle ?? (remaining !== null ? `약 ${formatDuration(remaining)}` : formatDuration(elapsed))}</strong>
      </div>
      <div className="run">
        <p className="activity">{stoppingText ?? (unknownTotal ? job.activity + ' · 진행량 확인 중' : job.activity)}</p>
        <div
          className={`bar${percent === null && !stoppingText ? ' busy' : ''}`}
          role="progressbar"
          aria-label="진행"
          aria-valuemin={percent !== null ? 0 : undefined}
          aria-valuemax={percent !== null ? 100 : undefined}
          aria-valuenow={percent ?? undefined}
          aria-valuetext={stoppingText ?? (unknownTotal ? '확인 중' : undefined)}
        >
          {!stoppingText && <span style={percent !== null ? { transform: `scaleX(${percent / 100})` } : undefined} />}
        </div>
        <ol className="steps">
          {steps.map((step, i) => {
            const position = retypeset ? 2 : unread ? i + 1 : i
            let state = position < stageIndex ? 'done' : position === stageIndex ? 'current' : 'todo'
            // 읽거나 쓰는 동안 뒤에서 번역도 돈다
            if (position === 1 && (translatingAlongside || typesettingAlongside)) state = 'current'
            return (
              <li key={step.key} className={`step ${state}`}>
                <b>{step.title}</b>
                <span className="num">{state === 'todo' ? '기다리는 중' : state === 'done' ? '완료' : stoppingText ?? step.sub}</span>
              </li>
            )
          })}
        </ol>
      </div>
      <p className="progress-foot">{job.stopping || stopPhase === 'stopping' ? stoppingLine(job) : stoppingText ?? hint}</p>
      <Notices job={job} />
    </section>
  )
}

function ResultNotice({ job, book, onFill }: { job: Job; book: Book; onFill: () => void }) {
  const unanswered = job.status === 'incomplete' && !job.pages.length && book.status !== 'missing' ? unansweredPages(book) : []
  let tone = 'info'
  let text = job.message
  if (job.status === 'done') {
    text = isPageMode(job.mode)
      ? `고른 ${job.pages.length}쪽을 다시 번역했습니다. 전의 번역이 더 나으면 그 쪽을 열어 ‘이 쪽’ 메뉴에서 되돌릴 수 있습니다.`
      : job.pages.length
        ? `고친 ${job.pages.length}쪽을 다시 썼습니다.`
        : job.mode === 'retypeset'
          ? '글자를 다시 썼습니다.'
          : job.mode === 'rebreak'
            ? '줄바꿈을 다듬어 다시 썼습니다.'
            : '번역을 모두 끝냈습니다.'
  } else if (job.status === 'incomplete') {
    tone = 'warning'
    text = incompleteLine(job, book)
  } else if (job.status === 'error') {
    tone = 'error'
  }
  // 이번에 새로 쓴 쪽과 걸린 시간 (단계별 시간 같은 개발용 기록은 '자세한 기록'에)
  const written = Math.max(0, job.pages_done - job.pages_skipped)
  const recap =
    written && !job.pages.length
      ? `이번에 ${written}쪽을 ${formatDuration(job.elapsed_sec)} 만에 끝냈습니다.` +
        (job.pages_skipped ? ` 전에 끝낸 ${job.pages_skipped}쪽은 그대로 두었습니다.` : '')
      : ''
  return (
    <section className="result" aria-label="지난 작업 결과">
      <div className={`notice ${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
        {tone === 'info' ? <CheckIcon /> : <AlertIcon />}
        <span className="grow">{text}</span>
        {job.error_kind === 'translation_unavailable' && (
          <a className="btn small" href="#/settings/translate">
            연결 확인하기
          </a>
        )}
        {job.error_kind === 'gpu_memory' && (
          <a className="btn small" href="#/settings/computer">
            배치 크기 바꾸기
          </a>
        )}
        <FillLink book={book} pages={unanswered} onFill={onFill} />
      </div>
      {recap && <p className="num" style={{ fontSize: 13, color: 'var(--tone)' }}>{recap}</p>}
      <Notices job={job} />
    </section>
  )
}

/** 번역을 받지 못한 대사가 남은 첫 쪽을 열어 직접 채우게 하는 단추. */
const FillLink = ({ book, pages, onFill }: { book: Book; pages: number[]; onFill: () => void }) =>
  pages.length > 0 && (
    <a className="btn small" href={`#/book/${book.id}/page/${pages[0]}`} onClick={onFill}>
      {pages.length > 1 ? `${pages[0]}쪽부터 ` : ''}직접 입력
    </a>
  )

/** 번역을 받지 못한 대사가 있어 완성하지 못한 쪽 번호 (1부터). */
const unansweredPages = (book: Book) =>
  (book.pages ?? []).flatMap((page, index) => (page.failed_lines && !page.typeset ? [index + 1] : []))

/** 끝내지 못한 작업의 결과 문구 — 무엇이 남았고 어느 단추로 마저 하는지. */
function incompleteLine(job: Job, book: Book): string {
  if (isPageMode(job.mode)) return '고른 쪽을 끝까지 다시 만들지 못했습니다. 그 쪽을 열어 확인하세요.'
  if (job.pages.length) {
    // 고른 쪽만 다시 쓴 경우 — 저장까지 끝난 쪽만 done_pages에 들어온다
    const written = new Set(job.done_pages.map((p) => p.name))
    const failed = job.pages.filter((name) => !written.has(name))
    if (failed.length) {
      const names = (book.pages ?? []).map((p) => p.name)
      const numbers = failed.map((name) => names.indexOf(name) + 1).filter((n) => n > 0).sort((a, b) => a - b)
      const which = numbers.length ? pageNumbers(numbers) : `고친 쪽 가운데 ${failed.length}쪽`
      return `${which}을 다시 쓰지 못했습니다. 고친 대사는 저장되어 있습니다. ‘고친 쪽 다시 쓰기’를 누르면 다시 시도합니다.`
    }
  } else if (book.failed_lines) {
    const pages = unansweredPages(book)
    const where = pages.length ? ` (${pageNumbers(pages)})` : ''
    return `번역을 받지 못한 대사가 ${book.failed_lines}개 남았습니다${where}. ‘이어서 번역’을 누르면 그 대사만 다시 요청합니다. 그래도 받지 못하면 그 쪽을 열어 직접 입력하세요.`
  } else {
    const left = (book.pages ?? []).filter((p) => !p.typeset).length
    if (left) return `아직 만들지 못한 쪽이 ${left}쪽 남았습니다. ‘이어서 번역’을 누르면 남은 쪽만 마저 합니다.`
  }
  return job.message || '끝나지 않은 쪽이 있습니다. ‘이어서 번역’으로 남은 쪽을 마저 하세요.'
}

function Notices({ job }: { job: Job }) {
  const logRef = useRef<HTMLPreElement>(null)
  const warnings = job.notices.slice(-3)
  return (
    <>
      {warnings.length > 0 && (
        <div className="notices">
          {warnings.map((n, i) => (
            <div key={i} className={`notice ${n.level === 'error' ? 'error' : 'warning'}`}>
              <AlertIcon size={16} />
              <span className="grow">{n.message}</span>
              {n.settings && (
                <a className="link" href={`#/settings/${n.settings}`}>
                  설정 보기
                </a>
              )}
            </div>
          ))}
        </div>
      )}
      {job.log.length > 0 && (
        <details className="log" onToggle={() => logRef.current?.scrollTo(0, logRef.current.scrollHeight)}>
          <summary>자세한 기록</summary>
          <pre ref={logRef}>{job.log.join('\n')}</pre>
        </details>
      )}
    </>
  )
}

