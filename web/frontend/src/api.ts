// 파이썬 서버(web/server.py)와 주고받는 모양과 부르는 함수.

// failed_lines: 번역을 받지 못한 대사 수, edited_at: 이 쪽 그림에 아직 들어가지 않은 고침을 저장한 시각(초, 없으면 0)
export type PageInfo = {
  name: string
  typeset: boolean
  translated: boolean
  failed_lines: number
  version: number
  edited_at: number
  replaced: boolean // 다시 번역하기 전의 번역이 남아 있어 되돌릴 수 있는지
}

export type BookStatus = 'new' | 'partial' | 'needs_retry' | 'done' | 'missing'

export type Book = {
  id: string
  title: string
  input_dir: string
  archived: boolean // 원본이 압축 파일인지
  output_dir: string
  old: boolean // 아직 책장으로 옮기지 않은 예전 방식의 책
  // 이 책이 든 책장 폴더 — 폴더에 넣지 않은 책은 둘 다 빈 글
  folder_id: string
  folder_title: string
  opened_at?: number
  status: BookStatus
  page_count: number
  typeset_count: number
  complete: boolean // 모든 쪽을 완성했는지
  translated_count: number
  line_count: number
  failed_lines: number // 요청했지만 번역을 받지 못한 대사 수
  edited_count: number // 고친 대사가 아직 그림에 들어가지 않은 쪽 수
  absent_count: number // 완성해 두었는데 원본에서 그림이 빠져 보이지 않는 쪽 수
  last_read: string | null // 마지막으로 읽던 쪽 이름
  cover: string | null
  cover_version?: number // 표지로 쓰는 쪽의 그림 버전 (아직 쓴 쪽이 없으면 0)
  pages?: PageInfo[]
}

export type ExportFormat = 'cbz' | 'zip'

/** 완성한 쪽만 묶은 파일을 브라우저로 내려받는다 — what은 'books/번호'나 'folders/번호'. */
export function downloadExport(what: string, format: ExportFormat) {
  const link = document.createElement('a')
  link.href = `/api/${what}/export/${format}`
  link.download = ''
  link.click()
}

/** 책장 폴더 — 책장 안의 실제 폴더(dir)라 책이 없어도 남는다. old면 아직 책장으로 옮기지 않은 예전 방식의 책이 들어 있다. */
export type ShelfFolder = { id: string; title: string; dir: string; created_at: number; old: boolean }

export type Failed = { title: string; message: string }[]

/** 책을 넣은 결과 — 새로 넣은 책, 이미 있던 책, 원본의 위치만 다시 연결한 책, 전에 번역해 둔 것을 이어받은 책, 넣지 못한 것. */
export type Added = {
  added: Book[]
  already: Book[]
  linked: Book[]
  resumed: Book[]
  failed: Failed
  left_out: { title: string; pages: number }[] // 책 폴더의 하위 폴더나 책들을 묶은 폴더에 있어 넣지 않은 그림
}

/** 아직 책장으로 옮기지 않은 예전 방식의 책 (web/old_library.py) — resumed는 옮기다 멈춘 적이 있는지, moving은 지금 옮기는 중일 때의 진행. */
export type OldLibrary = {
  books: number
  bytes: number
  resumed: boolean
  moving: { done: number; total: number; title: string } | null
  failed: Failed
}

/** 이전 딸깍 폴더에서 가져올 수 있는 것 — 책 수와 크기, 사전 항목 수, 설정이 있는지. */
export type OldProgram = { path: string; books: number; bytes: number; terms: number; settings: boolean }

export type JobStatus = 'running' | 'done' | 'incomplete' | 'stopped' | 'error'
export type JobStage = 'preparing' | 'reading' | 'translating' | 'typesetting'

export type LineStatus = 'pending' | 'translated' | 'failed' | 'excluded'

/** 쪽 하나의 대사 — box는 원본 그림 픽셀 좌표 (x1, y1, x2, y2). 글자 모양 값(font·size·style·slant·angle)이 비면 자동. */
/** 글을 쓰는 방향 — 빈 값은 자동이거나 모름. */
export type Direction = '' | 'horizontal' | 'vertical'

export type Line = {
  id: string
  kind: 'bubble' | 'freeform'
  box: [number, number, number, number]
  original: string
  translation: string
  status: LineStatus
  note: string | null
  font: string // 고른 글꼴 파일 이름 (빈 값 = 자동)
  size: number | null // 정한 글자 크기 px
  size_drawn: number | null // 지난번 식자가 그린 크기
  size_source: number // 원문에서 잰 크기
  style: string // 고른 글씨체 (빈 값 = 자동) — 대사는 굵기와 상관없이 standard
  style_auto: string // 자동일 때 그리는 글씨체
  weight: string // 고른 굵기 (빈 값 = 자동)
  weight_auto: string // 대사로 쓸 때의 자동 굵기 (모르면 빈 값)
  translation_auto: string | null // 번역문을 고치기 전의 자동 번역문 (고친 적이 없으면 null)
  slant: boolean | null // 기울여 쓰기 (null = 자동)
  angle: number | null // 정한 회전 각도 ° (가로로 쓰는 글에만 먹는다)
  angle_auto: number // 자동으로 돌리는 각도 ° (아직 안 그렸으면 원문에서 잰 기울기)
  offset: [number, number] | null // 글을 옮긴 만큼 (쪽 화소, 가로·세로 — null = 식자가 정한 자리)
  direction: Direction // 정한 쓰는 방향 (빈 값 = 자동)
  width: number | null // 정한 글 상자 폭 px (null = 자동, 가로로 쓰는 글에만 먹는다)
  color: string // 정한 글자색 '#rrggbb' (빈 값 = 자동)
  rim: string // 정한 테두리색 '#rrggbb', 'none' = 테두리 없음 (빈 값 = 자동)
  drawn_box: [number, number, number, number] | null // 지난번 식자가 글자를 그린 자리 (모르면 null)
  direction_drawn: Direction // 지난번에 쓴 방향·글자색·테두리색 (모르면 빈 값)
  color_drawn: string
  rim_drawn: string
  score: number | null // 글자 탐지 점수 (예전에 번역한 책은 없음)
  added: boolean // 사용자가 자리와 번역을 직접 넣은 글
  erase: boolean // 번역 없이 글자만 지우는 자리
  erased: string // 글자만 지우기로 하기 전의 번역
}

/** 대사 하나에 저장할 고침 — 넣은 칸만 바꾼다. 글자 모양은 빈 값·null이면 자동으로 돌린다. */
export type LineEdit = {
  translation?: string
  erase?: boolean // 참이면 번역 없이 글자만 지운다
  font?: string
  size?: number | null
  style?: string
  weight?: string
  slant?: boolean | null
  angle?: number | null
  offset?: [number, number] | null
  direction?: Direction
  width?: number | null
  color?: string
  rim?: string
  box?: Line['box'] // 새로 넣는 대사(번호가 '+'로 시작)의 자리
}

export type PageLines = {
  page: string
  weights: { id: string; label: string }[]
  size: [number, number]
  version: string
  has_page: boolean
  lines: Line[]
  styles: Choice[] // 고를 수 있는 글씨체 칸
  style_fonts: Record<string, string> // 글씨체 칸마다 쓰는 글꼴 파일 — 대사는 굵기(standard·semibold·shouting)마다
  fonts: string[] // 고를 수 있는 글꼴 파일
  font_labels?: Record<string, string> // 윈도우에 설치된 글꼴의 화면 이름 (파일 이름 → 글꼴 이름)
  size_range: [number, number]
  angle_range: [number, number]
  width_range: [number, number]
}

export type Job = {
  book_id: string
  title: string
  mode: RunMode | PageMode
  pages: string[] // 고른 쪽만 다시 쓰거나 다시 번역할 때 그 쪽들
  status: JobStatus
  stopping: boolean
  stage: JobStage
  substage: string
  batch: number
  batches: number
  pages_done: number
  pages_total: number
  pages_skipped: number
  eta_sec: number | null
  elapsed_sec: number
  stage_elapsed_sec: number
  done_pages: { name: string; at: number }[]
  notices: { level: string; message: string; settings: string }[] // settings: 알림을 풀 설정 영역 (없으면 빈 값)
  log: string[]
  message: string
  error_kind: string
  activity: string
  translation: { done: number; total: number } | null // 뒤에서 도는 번역 묶음 (읽는 동안에도)
  download: { label: string; done: number; total: number; index: number; count: number } | null // 처음 한 번 받는 모델 파일
  started_at: number
  version: number
  received_at?: number
}

// held: 대기열을 다시 돌려야 차례가 온다 (멈춰 둔 동안에도 하는 일이면 false)
export type QueueItem = { book_id: string; title: string; mode: QueueMode; pages: string[]; held: boolean }

// rebreak: 줄바꿈 다듬기 — 번역은 그대로 두고 끊어 읽을 자리만 물어 글자를 다시 쓴다
export type RunMode = 'resume' | 'fresh' | 'retypeset' | 'rebreak'
// edited: 고친 대사가 아직 그림에 들어가지 않은 쪽만 다시 쓴다 (차례가 오면 그 쪽들을 고른 retypeset 작업이 된다)
export type QueueMode = RunMode | PageMode | 'edited'
// 고른 쪽만 다시 번역한다 — retranslate는 번역만 새로 받고, reread는 글 찾기부터 다시 한다
export type PageMode = 'retranslate' | 'reread'
export const isPageMode = (mode: QueueMode): mode is PageMode => mode === 'retranslate' || mode === 'reread'
/** 책 전체를 다루는 작업인지. */
export const isWholeBook = (mode: QueueMode): mode is RunMode => mode !== 'edited' && !isPageMode(mode)

// 서버가 흘려보내는 상태 — 마지막 작업과 대기열
export type Work = {
  job: Job | null
  queue: QueueItem[] // 차례를 기다리는 책
  paused: string // 대기열을 멈춘 까닭 (멈추지 않았으면 빈 글) — 멈춘 동안에도 고친 쪽(edited)과 방금 시킨 쪽은 한다
  skipped: { book_id: string; title: string; message: string }[] // 끝내지 못하고 넘어간 책
  // 고른 쪽만 다시 번역한 결과 — 쪽마다 마지막 것. revision: 결과가 나온 번호, kept: 전의 번역이 남아 되돌릴 수 있는지
  page_results: { book_id: string; page: string; revision: number; ok: boolean; message: string; kept: boolean }[]
  revision: number // 작업이나 대기열이 바뀔 때마다 느는 번호
}

// horizontal_scale (읽기 전용): 말풍선 안 보통 크기 대사를 그 글씨체로 그릴 때의 장평 — 미리보기가 따른다
// can_turn_off = 따로 글꼴을 쓰지 않게 끌 수 있는 칸, off = 꺼 둠 (저장할 때는 plain_styles에 { 칸: 끌지 })
export type FontChoice = {
  style: string
  label: string
  sample: string
  file: string
  lost: string // 골랐지만 파일이 없어 file로 대신하는 글꼴 (빈 값 = 없음)
  horizontal_scale?: number
  can_turn_off?: boolean
  off?: boolean
}

/** 고른 설정을 쓰지 못해 다른 값으로 대신하는 것 — settings는 고칠 설정 영역 (빈 값 = 모든 영역). */
export type SettingNotice = { message: string; settings: string }

export type Settings = {
  notices: SettingNotice[]
  translation_backend: string // 선택값: auto / antigravity / claude / codex
  translation_choices: Choice[]
  translation_active: string | null // 지금 실제로 쓰는 CLI
  translation_models: Record<string, string>
  translation_efforts: Record<string, string>
  translation_effort_default: string // 읽기 전용 — 권장 표시와 저장 값이 없을 때 쓰는 값 (config.DEFAULT_TRANSLATION_EFFORT)
  translation_backends: TranslationBackend[] // 모델 목록을 아직 못 읽은 것은 ready가 false — /api/settings/translation-backends로 받는다
  sessions: number
  sessions_range: [number, number]
  sessions_default: number
  agy_path: string
  vertical_text: boolean
  // 배치 크기(기본 크기의 %) — 저장할 때는 batch_scale에 choices의 id. 기본 크기는 그래픽카드 메모리 16GB에 맞춘 값
  batch_scale?: { value: number; default: number; choices: { id: number; label: string }[] }
  narration_as_standard: boolean
  fit_translation: boolean // 좁은 말풍선만 짧은 번역을 한 번 더 받기 (기본 끔, config.ENABLE_FIT_TRANSLATION)
  polish_translation?: boolean // 묶음마다 번역을 한 번 더 읽혀 번역한 티가 나는 대사 다듬기 (기본 끔, config.POLISH_TRANSLATION)
  translate_sfx?: boolean // 효과음·의태어도 번역하고 지워 쓰기 (기본 끔)
  slant_exclamations: boolean // 뾰족한 말풍선의 굵은 느낌표 대사를 가로쓰기일 때 글자마다 기울여 쓰기 (기본 끔, config.SLANT_EXCLAMATIONS)
  // 맞닿은 말풍선의 글자 크기 맞추기 방식: small(작은 쪽·기본) · large(큰 쪽) · none(보정 안 함)
  pair_size_mode?: { value: string; default: string; choices: Choice[] }
  // 그림 선·낙서를 글자로 잡은 상자 거르기 세기 — 저장할 때는 artwork_filter에 choices의 id (config.ARTWORK_FILTER)
  artwork_filter?: { value: string; default: string; choices: Choice[] }
  // 번역 지침(문체·말투·표기): value = 지금 쓰는 지침, default = 기본 지침, custom = 고친 지침을 쓰는지, max = 최대 글자 수.
  // 저장할 때는 translation_guide에 글 — 비우거나 기본 지침과 같으면 기본 지침으로 돌아간다 (config.TRANSLATION_GUIDE)
  translation_guide?: { value: string; default: string; custom: boolean; max: number }
  fonts: FontChoice[]
  // 굵은 대사: choice = 고른 글꼴 파일(빈 값 = 자동, 저장할 때는 bold_font에 파일 이름이나 빈 값),
  // 나머지는 실제로 그릴 글꼴(읽기 전용) — synthetic = 자동인데 굵은 파일이 없어 보통 글꼴을 합성 굵게,
  // lost = 골랐지만 파일이 없는 글꼴, emboldened = 굵은 파일이 있어도 획이 충분히 굵지 않아 합성 굵게를 더함 (synthetic이면 늘 true), horizontal_scale = 굵은 대사의 장평
  bold_font: { choice: string; lost: string; file: string; weight: number; synthetic: boolean; emboldened?: boolean; horizontal_scale?: number }
  // 중간 굵기 대사(보통보다 굵고 굵은 대사보다 가는 원문): choice = 고른 글꼴 파일(빈 값 = 따로 글꼴을 쓰지 않음, 저장할
  // 때는 middle_font에 파일 이름이나 빈 값), 나머지는 실제로 그릴 글꼴(읽기 전용) — synthetic = 평범한 대사 글꼴에
  // 굵기를 더해 그림, embolden = 그때 더하는 합성 굵기 배율(파일로 그리면 0), share = 그 배율이 굵은 대사 합성 굵기를 따라가는 몫, horizontal_scale = 중간 굵기 대사의 장평
  middle_font?: { choice: string; lost: string; file: string; weight: number; synthetic: boolean; embolden: number; share?: number; horizontal_scale?: number }
  // 굵은 대사에 더하는 합성 굵기 배율: value = 지금 그릴 값(자동이면 글꼴로 정한 값), auto = 자동인지.
  // 저장할 때는 bold_embolden에 0~max 숫자, 자동은 null
  bold_embolden: { value: number; auto: boolean; max: number; step: number }
  // 켜면 굵은 대사를 따로 글꼴 없이 평범한 대사 글꼴로 그리고 굵기만 bold_embolden만큼 키운다 (굵은 대사 글꼴 고르기는 쓰지 않음)
  bold_from_standard?: boolean
  // 말풍선 밖 글자 테두리 두께 배율 (1 = 저절로 정한 두께 그대로, 0 = 테두리 없음). 저장할 때는 freeform_rim에 숫자
  freeform_rim?: { value: number; max: number; step: number }
  // 말풍선 밖 가로 글이 원래 자리에 원문 크기로 안 들어갈 때 먼저 할 일(글자 줄이기·자리 넓히기) — 저장할 때는
  // freeform_fit_mode에 choices의 id. 줄이는 한도(원문 크기의 %, 저장은 freeform_shrink_min에 정수)와 넓히는 한도(원래
  // 상자 폭의 배, 1 = 넓히지 않음, 저장은 freeform_widen_max에 숫자). 예시 그림은 /api/settings/freeform-preview
  freeform_fit_mode?: { value: string; default: string; choices: Choice[] }
  freeform_shrink_min?: { value: number; range: [number, number]; default: number; step: number }
  freeform_widen_max?: { value: number; range: [number, number]; default: number; step: number }
  // 말풍선 안 평범한 대사·중간 굵기 대사·굵은 대사의 장평(%) — 저장할 때는 dialogue_width에 range 안 정수
  dialogue_width?: { value: number; range: [number, number]; default: number; step: number }
  font_files: string[]
  font_labels?: Record<string, string> // 윈도우에 설치된 글꼴의 화면 이름 (파일 이름 → 글꼴 이름)
}

// 말풍선 밖 글 맞춤 설정의 예시 — image는 그 설정으로 식자한 PNG(data URL), size_percent는 그린 글자 크기(원문의 %),
// width_ratio는 글을 앉힌 자리 폭(원래 자리의 배)
export type FreeformPreview = { image: string; size_percent: number; width_ratio: number }

// 사전 항목 — 번역할 원문에 source가 나오면 target 표기를 그대로 쓴다 (모든 책)
export type DictionaryEntry = { source: string; target: string }
// 이 책이 원문을 어떻게 옮겼는지 — old 짐작한 표기(모르면 빈 값, 새 표기와 같을 수 있음), lines 그 원문이 나오는 번역한 대사 수,
// current 사전에 이미 있는 표기(없으면 빈 값)
export type DictionaryGuess = { old: string; lines: number; current: string }
// 사전에 넣은 결과 — lines 바꾼 대사 수, pages 다시 쓸 쪽, revision 그때의 작업 상태 번호
export type DictionaryAdd = DictionaryEntry & {
  lines: number
  pages: string[]
  terms: DictionaryEntry[]
  revision: number
}

export type System = {
  agy_found: boolean // agy(Antigravity CLI)만의 뜻 — 번역 연결 여부는 translation_found
  agy_path: string | null
  translation_found: boolean
  translation_backend: string | null
  translation_login: boolean | null // 그 AI에 로그인돼 있는지 — 아직 확인하지 못했으면 null
  gpu: string | null
  busy: boolean
  notices: SettingNotice[]
}

/** 번역 AI 하나의 연결 상태 (web/ai_connect.py). */
export type Ai = {
  id: string
  service: string // AI 이름 (Claude · ChatGPT · Gemini)
  label: string // 그 AI를 쓰게 해 주는 프로그램 이름
  account: string // 로그인할 계정
  found: boolean
  login: boolean | null // 아직 확인하지 못했으면 null
  command: string // 직접 연결할 때 쓰는 명령
}
// connecting: 지금 하는 연결(설치 중 · 로그인 기다림, again이면 만료된 로그인을 다시 하는 중), failure: 마지막 연결이 실패한 까닭
export type AiStatus = {
  backends: Ai[]
  connecting: { id: string; stage: 'install' | 'login'; again: boolean } | null
  failure: { id: string; message: string } | null
}

export type Choice = { id: string; label: string }
export type TranslationBackend = {
  id: string
  label: string
  found: boolean
  path: string | null
  ready: boolean // 모델 목록을 다 읽었는지 — 아니면 models와 efforts가 비어 있다
  failed: boolean // 모델 목록을 읽지 못해 기본 모델만 있다
  models: (Choice & { efforts?: Choice[] })[] // 첫 항목은 id ''(기본). efforts가 있으면 그 모델은 그 값만 받는다
  efforts: Choice[] // 비면 생각 깊이 칸을 숨긴다
}

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...init })
  } catch (e) {
    if ((e as Error).name === 'TimeoutError') throw new ApiError('프로그램이 응답하지 않습니다. 잠시 뒤 다시 시도하세요.', 0)
    throw new ApiError('프로그램과 연결이 끊겼습니다. 딸깍을 실행한 창이 켜져 있는지 확인하세요.', 0)
  }
  const data = await res.json().catch(() => undefined)
  if (!res.ok) throw new ApiError(data?.message || `요청이 실패했습니다 (${res.status})`, res.status)
  if (data === undefined) throw new ApiError('프로그램의 응답을 읽지 못했습니다. 잠시 뒤 다시 시도하세요.', res.status)
  return data as T
}

export const post = <T>(path: string, body: unknown = {}) =>
  api<T>(path, { method: 'POST', body: JSON.stringify(body) })

export const put = <T>(path: string, body: unknown) => api<T>(path, { method: 'PUT', body: JSON.stringify(body) })

export function pageUrl(bookId: string, name: string, kind: 'original' | 'translated', width = 0, version = 0) {
  const params = new URLSearchParams()
  if (width) params.set('w', String(width))
  if (version) params.set('v', String(version))
  const query = params.toString()
  return `/api/books/${bookId}/pages/${encodeURIComponent(name)}/${kind}${query ? `?${query}` : ''}`
}
