import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, pageUrl, post, type Book, type Job, type RunMode } from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { formatDuration, go, replaceRoute, useDocumentTitle, useNow } from '../hooks'
import { statusLine } from '../bookStatus'
import { AlertIcon, CheckIcon, FolderIcon, MoreIcon, PauseIcon, PlayIcon, ReadIcon } from '../icons'
import { queueNames, stoppingLine, translationLeft } from '../jobText'
import { Reader } from './Reader'

type Confirm = null | 'fresh' | 'remove'

/** page: 주소에 적힌 크게 보는 쪽 (1부터, 없으면 null). */
export function BookScreen({ id, page }: { id: string; page: number | null }) {
  const { job, toast, refreshBooks } = useApp()
  const [book, setBook] = useState<Book | null>(null)
  const [error, setError] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)
  const [confirm, setConfirm] = useState<Confirm>(null)
  const [starting, setStarting] = useState(false)

  // 크게 보는 쪽은 주소에 둔다 — 새로 고침·뒤로 가기에도 같은 쪽이 열린다. 쪽을 넘길 때는 기록을 늘리지 않고,
  // 이 화면에서 연 쪽 보기를 닫을 때는 뒤로 가서 책 화면 기록이 겹치지 않게 한다
  const openedHere = useRef(false)
  const view = (index: number) => {
    openedHere.current = true
    go(`book/${id}/page/${index + 1}`)
  }
  const turn = (index: number) => replaceRoute(`book/${id}/page/${index + 1}`)
  const closeView = () => {
    if (openedHere.current) {
      openedHere.current = false
      window.history.back()
    } else replaceRoute(`book/${id}`)
  }

  const load = useCallback(async () => {
    try {
      setBook(await api<Book>(`/api/books/${id}`))
      setError('')
    } catch (e) {
      setError((e as Error).message)
    }
  }, [id])

  useEffect(() => {
    load()
    // 탐색기에서 파일을 바꾸고 돌아왔을 때도 지금 상태를 보여 준다
    const onFocus = () => document.visibilityState === 'visible' && load()
    window.addEventListener('focus', onFocus)
    document.addEventListener('visibilitychange', onFocus)
    return () => {
      window.removeEventListener('focus', onFocus)
      document.removeEventListener('visibilitychange', onFocus)
    }
  }, [load])

  const mine = job && job.book_id === id ? job : null
  const running = mine?.status === 'running'
  const otherRunning = job && job.status === 'running' && job.book_id !== id
  const queue = job?.status === 'running' ? job.queue ?? [] : []
  const queuedAt = queue.findIndex((item) => item.book_id === id) // 차례를 기다리는 책이면 몇 번째인지 (0부터)

  // 이 책의 작업이 시작·끝나면 책 상태를 다시 읽는다. 차례를 기다리던 다음 책이 곧바로 시작되면 이 책이 끝났다는
  // 알림 없이 작업이 다음 책으로 넘어가므로, 작업이 이 책을 떠날 때도 다시 읽는다
  const mineKey = mine ? mine.status : ''
  useEffect(() => {
    load()
  }, [mineKey, load])

  // 이번 작업에서 새로 끝난 쪽 → 그림을 새로 불러올 버전. 한 쪽을 두 번 쓰면(의심 대사 확인 답으로 다시 쓴 쪽) 뒤의 것이
  // 남는다 — 같은 1초 안에 두 번 써도 버전이 달라지게 1/1000초까지 둔다
  const fresh = useMemo(() => new Map((mine?.done_pages ?? []).map((p) => [p.name, Math.round(p.at * 1000) / 1000])), [mine?.done_pages])

  useDocumentTitle(book?.title ?? '')

  const pageCount = book?.pages?.length ?? 0
  const viewing = page !== null && page >= 1 && page <= pageCount ? page - 1 : null

  // 읽기를 닫으면 마지막으로 본 쪽 타일로 초점과 화면을 옮긴다 — 읽는 동안 넘긴 만큼 목록도 따라간다
  const lastViewed = useRef<number | null>(null)
  useEffect(() => {
    if (viewing !== null) {
      lastViewed.current = viewing
      return
    }
    if (lastViewed.current === null) return
    const tile = document.querySelectorAll<HTMLElement>('.page-tile')[lastViewed.current]
    lastViewed.current = null
    tile?.focus({ preventScroll: true })
    tile?.scrollIntoView({ block: 'center' })
  }, [viewing])

  // 메뉴: 열면 첫 항목으로 초점, 바깥을 누르거나 Esc면 닫고 메뉴 버튼으로 초점을 돌린다
  const menuRef = useRef<HTMLDivElement>(null)
  const menuButtonRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!menuOpen) return
    menuRef.current?.querySelector<HTMLButtonElement>('button:not([disabled])')?.focus()
    const close = (focusButton: boolean) => {
      setMenuOpen(false)
      if (focusButton) menuButtonRef.current?.focus()
    }
    const onPointer = (e: PointerEvent) => {
      const target = e.target as Node
      if (!menuRef.current?.contains(target) && !menuButtonRef.current?.contains(target)) close(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close(true)
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        const items = Array.from(menuRef.current?.querySelectorAll<HTMLButtonElement>('button:not([disabled])') ?? [])
        const at = items.indexOf(document.activeElement as HTMLButtonElement)
        items[(at + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length]?.focus()
        e.preventDefault()
      }
    }
    document.addEventListener('pointerdown', onPointer)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('pointerdown', onPointer)
      document.removeEventListener('keydown', onKey)
    }
  }, [menuOpen])

  if (error) {
    return (
      <div className="notice error" role="alert">
        <AlertIcon />
        <span className="grow">{error}</span>
        <button className="btn small" onClick={() => go('')}>
          책장으로
        </button>
      </div>
    )
  }
  if (!book) return <p style={{ color: 'var(--tone)' }}>불러오는 중…</p>

  const pages = book.pages ?? []
  const isTypeset = (name: string, typeset: boolean) => typeset || fresh.has(name)
  // 번역을 받은 쪽부터 쓰는 동안(남은 번역이 있을 때)은 아직 안 쓴 첫 쪽이 번역을 기다리는 쪽일 수 있어 표시하지 않는다
  const currentIndex =
    running && mine?.stage === 'typesetting' && !translationLeft(mine)
      ? pages.findIndex((p) => !isTypeset(p.name, p.typeset))
      : -1

  const start = async (mode: RunMode) => {
    setMenuOpen(false)
    setStarting(true)
    try {
      await post(`/api/books/${id}/run`, { mode })
      refreshBooks()
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setStarting(false)
    }
  }

  const stop = async () => {
    try {
      await post('/api/job/stop') // '멈추는 중'은 진행 상황 칸에 바로 보인다. 기다리던 책도 시작하지 않는다
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  // 다른 책을 번역하는 동안에는 이 책을 차례에 세운다 — 앞 책이 끝나면 저절로 시작한다
  const enqueue = async () => {
    if (starting) return
    setStarting(true)
    try {
      await post('/api/queue', { book_ids: [id], mode: 'resume' })
      toast('차례에 넣었습니다. 앞 책이 끝나면 저절로 시작합니다.')
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setStarting(false)
    }
  }

  const dequeue = async () => {
    try {
      await api(`/api/queue/${id}`, { method: 'DELETE' })
      toast('차례에서 뺐습니다.')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  const openFolder = async (which: 'output' | 'input') => {
    setMenuOpen(false)
    try {
      await post(`/api/books/${id}/open`, { which })
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  const remove = async () => {
    setConfirm(null)
    try {
      await api(`/api/books/${id}`, { method: 'DELETE' })
      await refreshBooks()
      go('')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  let primary = null
  if (running) {
    primary = (
      <button className="btn" onClick={stop} aria-disabled={mine?.stopping}>
        {mine?.stopping ? <span className="spinner" aria-hidden="true" /> : <PauseIcon />}
        {mine?.stopping ? '멈추는 중…' : queue.length ? '모두 멈추기' : '멈추기'}
      </button>
    )
  } else if (queuedAt >= 0) {
    primary = (
      <button className="btn" onClick={dequeue}>
        차례에서 빼기
      </button>
    )
  } else if (book.status === 'done') {
    primary = (
      <button className="btn primary" onClick={() => view(0)}>
        <ReadIcon />
        읽기
      </button>
    )
  } else if (book.status !== 'missing') {
    const label = otherRunning ? '차례에 넣기' : book.status === 'new' ? '번역 시작' : '이어서 번역'
    primary = (
      <button className="btn primary" onClick={() => (otherRunning ? enqueue() : start('resume'))} aria-disabled={starting}>
        {starting ? <span className="spinner" aria-hidden="true" /> : <PlayIcon />}
        {label}
      </button>
    )
  }

  // 제목 아래 한 줄: 쪽 수, 지금 상태, 결과 폴더 이름 (전체 경로는 가리키면 보인다)
  const line = statusLine(book, job)
  const state =
    running || queuedAt >= 0 || (book.status !== 'done' && book.status !== 'new')
      ? line
      : { text: book.status === 'done' ? '번역 완료' : '시작 전', tone: '' }
  const outputName = book.output_dir.split(/[\\/]/).filter(Boolean).pop() ?? book.output_dir

  return (
    <>
      <header className="book-head">
        <div className="titles">
          <h1>{book.title}</h1>
          <div className="facts">
            <span className="num">{book.page_count}쪽</span>
            {book.status !== 'missing' && <span className={`num ${state.tone}`}>{state.text}</span>}
            <span className="path" title={book.output_dir}>
              결과 폴더: {outputName}
            </span>
          </div>
        </div>
        <div className="actions">
          {book.typeset_count > 0 && !running && (
            <button className="btn" onClick={() => openFolder('output')}>
              <FolderIcon />
              결과 폴더 열기
            </button>
          )}
          {primary}
          <button
            ref={menuButtonRef}
            className="btn icon"
            aria-label="더 보기"
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((open) => !open)}
          >
            <MoreIcon />
          </button>
          {menuOpen && (
            <div className="menu" role="menu" ref={menuRef}>
              {!running && book.translated_count > 0 && (
                <button role="menuitem" onClick={() => start('retypeset')} disabled={!!otherRunning}>
                  글자만 다시 쓰기 (번역은 그대로)
                </button>
              )}
              {!running && book.translated_count > 0 && (
                <button role="menuitem" onClick={() => start('rebreak')} disabled={!!otherRunning}>
                  줄바꿈 다듬기 (번역 AI에게 묻기)
                </button>
              )}
              {!running && book.status !== 'new' && (
                <button role="menuitem" onClick={() => { setMenuOpen(false); setConfirm('fresh') }} disabled={!!otherRunning}>
                  처음부터 다시 번역…
                </button>
              )}
              <button role="menuitem" onClick={() => openFolder('input')}>
                원고 폴더 열기
              </button>
              {!running && (
                <button role="menuitem" className="danger" onClick={() => { setMenuOpen(false); setConfirm('remove') }}>
                  책장에서 빼기…
                </button>
              )}
            </div>
          )}
        </div>
      </header>

      {book.status === 'missing' && (
        <div className="notice error" role="alert">
          <AlertIcon />
          <span className="grow">원고 폴더를 찾지 못했습니다: {book.input_dir} — 폴더를 옮겼다면 새 책으로 다시 여세요.</span>
        </div>
      )}
      {otherRunning && (
        <div className="notice info">
          <AlertIcon />
          <span className="grow">
            {queuedAt >= 0
              ? `차례를 기다리고 있습니다 (${queuedAt + 1}번째). ‘${job?.title}’ 번역${queuedAt ? `, 앞에 기다리는 ${queuedAt}권까지` : '이'} 끝나면 저절로 시작합니다.`
              : `지금 ‘${job?.title}’을(를) 번역하는 중입니다. 한 번에 한 권씩 번역합니다.${
                  book.status !== 'done' && book.status !== 'missing' ? ' ‘차례에 넣기’를 누르면 그 책이 끝난 뒤 저절로 시작합니다.' : ''
                }`}{' '}
            <a className="link" href={`#/book/${job?.book_id}`}>
              그 책 보기
            </a>
          </span>
        </div>
      )}

      {mine && <ProgressPanel job={mine} book={book} />}

      <section aria-label="쪽 목록">
        <div className="page-grid">
          {pages.map((page, index) => {
            const typeset = isTypeset(page.name, page.typeset)
            const version = fresh.get(page.name) ?? page.version
            const current = index === currentIndex
            return (
              <a
                key={page.name}
                className={`page-tile${current ? ' current' : ''}${typeset ? '' : ' pending'}`}
                href={`#/book/${id}/page/${index + 1}`}
                onClick={() => {
                  openedHere.current = true
                }}
                aria-label={`${index + 1}쪽 ${typeset ? '번역본' : '원본'} 크게 보기`}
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
                <span className="caption num">{current ? `${index + 1}쪽 쓰는 중` : index + 1}</span>
              </a>
            )
          })}
        </div>
      </section>

      {viewing !== null && (
        <Reader book={book} index={viewing} fresh={fresh} onIndex={turn} onClose={closeView} />
      )}

      {confirm && (
        <ConfirmDialog
          title={confirm === 'fresh' ? '처음부터 다시 번역하시겠습니까?' : '책장에서 빼시겠습니까?'}
          body={
            confirm === 'fresh'
              ? '지금 번역은 결과 폴더에 날짜를 붙여 백업해 두고, 글자 찾기부터 번역까지 다시 합니다. 번역 요청을 다시 보내므로 시간이 걸립니다.'
              : '책장 목록에서만 뺍니다. 원고 폴더와 결과 폴더의 파일은 그대로 남습니다.'
          }
          confirmLabel={confirm === 'fresh' ? '처음부터 다시 번역' : '책장에서 빼기'}
          danger={confirm === 'remove'}
          onCancel={() => setConfirm(null)}
          onConfirm={() => (confirm === 'fresh' ? (setConfirm(null), start('fresh')) : remove())}
        />
      )}
    </>
  )
}

function ProgressPanel({ job, book }: { job: Job; book: Book }) {
  const running = job.status === 'running'
  const now = useNow(running)
  const retypeset = job.mode === 'retypeset'
  const rebreak = job.mode === 'rebreak' // 줄바꿈 다듬기 — 읽기 없이 묻기와 다시 쓰기 두 단계
  const order = ['reading', 'translating', 'typesetting']
  const firstStage = rebreak ? 'translating' : 'reading'
  const stageIndex = running ? Math.max(0, order.indexOf(job.stage === 'preparing' ? firstStage : job.stage)) : 3

  if (!running) return <ResultNotice job={job} book={book} />
  // 서버 알림 사이에도 시간이 흐르게 — 마지막 알림을 받은 뒤 지난 시간을 더한다
  const drift = Math.max(0, (now - (job.received_at ?? now)) / 1000)
  const elapsed = job.elapsed_sec + drift
  const stageElapsed = job.stage_elapsed_sec + drift
  const eta = job.eta_sec !== null ? Math.max(0, job.eta_sec - drift) : null

  // 쪽을 읽는 동안에도 읽은 묶음부터 뒤에서 번역한다 — 그때는 '읽기'와 '번역'이 함께 도는 중
  const dl = job.stage === 'preparing' ? job.download : null // 처음 한 번 모델 파일을 받는 중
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
          : `답을 기다리는 중 (${formatDuration(stageElapsed)}째)`
      : tr && tr.total
        ? `받은 묶음 ${tr.done} / ${tr.total}`
        : ''
  const steps = retypeset
    ? [{ key: 'typesetting', title: '글자만 다시 쓰기', sub: `${job.pages_done} / ${job.pages_total || book.page_count}쪽` }]
    : rebreak
      ? [
          { key: 'translating', title: '끊어 읽을 자리 묻기', sub: translateSub || '답을 기다리는 중' },
          { key: 'typesetting', title: '글자 다시 쓰기', sub: `${job.pages_done} / ${job.pages_total || book.page_count}쪽` },
        ]
      : [
          {
            key: 'reading',
            title: '읽기',
            sub: job.stage === 'preparing'
              ? dl
                ? `모델 파일 받는 중 (${dl.index}/${dl.count})`
                : '모델 준비 중'
              : `${job.substage || '글자 찾기'}${job.batches > 1 ? ` (묶음 ${job.batch}/${job.batches})` : ''}`,
          },
          { key: 'translating', title: '번역', sub: translateSub },
          { key: 'typesetting', title: '지우고 쓰기', sub: `${job.pages_done} / ${job.pages_total || book.page_count}쪽` },
        ]

  const typesetting = job.stage === 'typesetting'
  const measured = typesetting || !!dl // 진행 막대를 채울 수 있는 때: 쪽 쓰기, 모델 파일 받기
  const percent = typesetting
    ? job.pages_total ? Math.round((job.pages_done / job.pages_total) * 100) : 0
    : dl ? Math.round((dl.done / Math.max(1, dl.total)) * 100) : 0
  const hint = rebreak
    ? typesetting
      ? '받은 자리에 맞춰 쪽마다 글자를 다시 씁니다. 끝난 쪽은 아래에서 바로 볼 수 있습니다.'
      : '번역문에서 끊어 읽기 좋은 자리를 번역 AI에게 묻고 있습니다. 번역은 바뀌지 않습니다.'
    : job.stage === 'preparing'
      ? dl
        ? '처음 한 번만 모델 파일을 받습니다. 받은 파일은 data/models 폴더에 두고 다음부터 그대로 씁니다.'
        : '모델을 준비하고 있습니다. 처음 한 번은 필요한 파일을 받느라 시간이 걸릴 수 있습니다.'
      : job.stage === 'translating'
        ? tr && tr.total
          ? '쪽은 다 읽었습니다. 남은 번역을 받는 대로 지우고 쓰기로 넘어갑니다.'
          : '번역 답을 기다리고 있습니다. 보통 1~2분 걸립니다.'
        : translatingAlongside
          ? '읽은 쪽부터 바로 번역을 맡기고, 그동안 다음 쪽을 읽습니다.'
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
  const remaining = typesetting && eta !== null

  return (
    <section className="panel" aria-label="진행 상황">
      <div className="run-head">
        <p className="activity">{job.stopping ? '멈추는 중입니다' : job.activity}</p>
        <div className="eta">
          <span>{remaining ? '남은 시간' : '걸린 시간'}</span>
          <strong className="num">{remaining ? `약 ${formatDuration(eta)}` : formatDuration(elapsed)}</strong>
        </div>
      </div>
      <div className="steps">
        {steps.map((step, i) => {
          const position = retypeset ? 2 : rebreak ? i + 1 : i
          let state = position < stageIndex ? 'done' : position === stageIndex ? 'current' : 'todo'
          // 읽거나 쓰는 동안 뒤에서 번역도 돈다
          if (position === 1 && (translatingAlongside || typesettingAlongside)) state = 'current'
          return (
            <div key={step.key} className={`step ${state}`}>
              <span className="dot">{state === 'done' ? <CheckIcon size={12} /> : i + 1}</span>
              <span className="label">
                <b>{step.title}</b>
                <span className="num">{state === 'todo' ? '기다리는 중' : state === 'done' ? '완료' : step.sub}</span>
              </span>
            </div>
          )
        })}
      </div>
      <div
        className={`bar${measured ? '' : ' busy'}`}
        role="progressbar"
        aria-label="진행"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={measured ? percent : undefined}
      >
        <span style={measured ? { width: `${percent}%` } : undefined} />
      </div>
      <p className="progress-foot">{job.stopping ? stoppingLine(job) : hint}</p>
      {!!job.queue?.length && !job.stopping && (
        <p className="queue-line">
          다음 차례: {queueNames(job.queue)} — ‘모두 멈추기’를 누르면 기다리는 책도 시작하지 않습니다.
        </p>
      )}
      <Notices job={job} />
    </section>
  )
}

function ResultNotice({ job, book }: { job: Job; book: Book }) {
  let tone = 'info'
  let text = job.message
  if (job.status === 'done') {
    text = job.pages.length
      ? `고친 ${job.pages.length}쪽을 다시 썼습니다.`
      : job.mode === 'retypeset'
        ? '글자를 다시 썼습니다.'
        : job.mode === 'rebreak'
          ? '줄바꿈을 다듬어 다시 썼습니다.'
          : '번역을 모두 끝냈습니다.'
  } else if (job.status === 'stopped') {
    text =
      job.mode === 'rebreak'
        ? '멈췄습니다. 메뉴의 ‘줄바꿈 다듬기’를 다시 누르면 이어서 합니다.'
        : '멈췄습니다. ‘이어서 번역’을 누르면 멈춘 곳부터 다시 합니다.'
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
          <a className="btn small" href="#/settings">
            연결 확인하기
          </a>
        )}
      </div>
      {recap && <p className="num" style={{ fontSize: 13, color: 'var(--tone)' }}>{recap}</p>}
      <Notices job={job} />
    </section>
  )
}

/** 끝내지 못한 작업의 결과 문구 — 무엇이 남았고 어느 단추로 마저 하는지. */
function incompleteLine(job: Job, book: Book): string {
  if (job.pages.length) {
    // 고른 쪽만 다시 쓴 경우 — 저장까지 끝난 쪽만 done_pages에 들어온다
    const written = new Set(job.done_pages.map((p) => p.name))
    const failed = job.pages.filter((name) => !written.has(name))
    if (failed.length) {
      const pages = book.pages ?? []
      const names = pages.map((p) => p.name)
      const numbers = failed.map((name) => names.indexOf(name) + 1).filter((n) => n > 0).sort((a, b) => a - b)
      const which = !numbers.length
        ? `고친 쪽 가운데 ${failed.length}쪽을`
        : numbers.length > 5
          ? `${numbers.slice(0, 5).join(', ')}쪽 등 ${numbers.length}쪽을`
          : `${numbers.join(', ')}쪽을`
      // '이어서 번역'은 결과가 없는 쪽을 모두 만들고 못 받은 번역도 다시 요청한다 — 다른 곳도 남았으면 함께 한다고 알린다
      const othersLeft = book.failed_lines > 0 || pages.some((p) => !p.typeset && !failed.includes(p.name))
      return `${which} 다시 쓰지 못했습니다. ‘이어서 번역’을 누르면 ${othersLeft ? '끝나지 않은 다른 쪽과 함께 ' : ''}다시 만듭니다.`
    }
  } else if (book.failed_lines) {
    return `번역을 받지 못한 대사가 ${book.failed_lines}개 남았습니다. ‘이어서 번역’을 누르면 그 대사만 다시 요청합니다.`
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

