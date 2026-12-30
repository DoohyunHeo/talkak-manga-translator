import { Fragment, useCallback, useEffect, useRef, useState, useSyncExternalStore, type FormEvent, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { Prose } from '../Prose'
import { api, post, put, type DictionaryAdd, type DictionaryEntry, type FreeformPreview, type Settings } from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { AiRow, CheckButton, ConnectionError, ManualConnect, useAiConnection } from '../AiConnect'
import { useDocumentTitle } from '../hooks'
import { AlertIcon, FolderIcon } from '../icons'

// 생각 깊이 이름 — 권장 표시는 서버가 알려 주는 기본값(translation_effort_default)에 붙인다
const EFFORT_LABELS: Record<string, string> = {
  low: '빠르게',
  medium: '보통',
  high: '꼼꼼하게',
  xhigh: '더 꼼꼼하게',
  max: '아주 꼼꼼하게',
  ultra: '가장 꼼꼼하게',
}

/** 목적격 조사 — 받침이 있으면 '을', 없으면 '를' (한글로 끝나지 않으면 '를'). */
function objectParticle(word: string) {
  const code = word.charCodeAt(word.length - 1) - 0xac00
  return code >= 0 && code < 11172 && code % 28 !== 0 ? '을' : '를'
}

function fontFamily(file: string) {
  let hash = 0
  for (const ch of file) hash = (hash * 31 + ch.charCodeAt(0)) | 0
  return `mb-font-${(hash >>> 0).toString(36)}`
}

type PreviewFontEntry = {
  listeners: Set<() => void>
  face?: FontFace
  loading: boolean
  failed: boolean
}

const previewFonts = new Map<string, PreviewFontEntry>()

async function loadPreviewFont(file: string, entry: PreviewFontEntry) {
  const wasFailed = entry.failed
  try {
    // FontFace를 만드는 순간 바로 실패해도 같은 글꼴을 기다리는 구독은 한 번의 시도를 공유한다.
    await Promise.resolve()
    if (previewFonts.get(file) !== entry) return
    const face = new FontFace(fontFamily(file), 'url(/api/fonts/' + encodeURIComponent(file) + ')', { weight: '1 1000' })
    const loaded = await face.load()
    if (previewFonts.get(file) !== entry) return
    document.fonts.add(loaded)
    entry.face = loaded
    entry.failed = false
  } catch {
    if (previewFonts.get(file) === entry) entry.failed = true
  } finally {
    if (previewFonts.get(file) === entry) {
      entry.loading = false
      if (entry.failed !== wasFailed) {
        for (const listener of [...entry.listeners]) {
          if (entry.listeners.has(listener)) listener()
        }
      }
    }
  }
}

function subscribePreviewFont(file: string, notify: () => void): () => void {
  if (!file) return () => {}
  let entry = previewFonts.get(file)
  if (!entry) {
    entry = { listeners: new Set(), loading: false, failed: false }
    previewFonts.set(file, entry)
  }
  const leased = entry
  const listener = () => notify() // 같은 함수로 여러 번 불러도 하나씩 따로 센다
  leased.listeners.add(listener)
  if (!leased.loading && !leased.face) {
    leased.loading = true
    void loadPreviewFont(file, leased)
  }
  return () => {
    if (!leased.listeners.delete(listener) || leased.listeners.size || previewFonts.get(file) !== leased) return
    // 읽기는 도중에 멈출 수 없다 — 아무도 쓰지 않게 된 글꼴은 다 읽어도 등록하지 않는다
    previewFonts.delete(file)
    if (leased.face) document.fonts.delete(leased.face)
  }
}

/** 글꼴 미리보기 — 서버가 내주는 글꼴 파일을 그대로 읽는다. 브라우저가 못 읽는 파일이면 true. */
function useFontFace(file: string): boolean {
  const subscribe = useCallback((notify: () => void) => subscribePreviewFont(file, notify), [file])
  const failed = useCallback(() => previewFonts.get(file)?.failed ?? false, [file])
  return useSyncExternalStore(subscribe, failed, () => false)
}

const PREVIEW_PX = 21 // 미리보기 글자 크기 (.preview)
const SLANT = 'skewX(-10deg)' // 외침 기울이기 — 식자와 같은 10도

// 글꼴 칸마다 일본 원문의 어떤 글씨를 그 글꼴로 쓰는지 (middle = 중간 굵기 대사 줄, bold = 굵은 대사 줄). 예문 그림은 그
// 글씨체를 대표하는 OFL 일본어 글꼴로 미리 그려 둔 것(public/jp-samples, 글꼴 목록은 그 폴더의 README.txt) — 사용자가
// 글꼴을 받을 필요는 없다
const SOURCE_NOTES: Record<string, { text: string; note: string }> = {
  standard: { text: '今日もよろしくね', note: '말풍선 속 보통 대사 글씨' },
  middle: { text: '任せておいて', note: '보통 대사보다 획이 조금 굵은 대사 — 힘주어 하는 말' },
  bold: { text: '待って!!', note: '획이 눈에 띄게 굵은 대사 — 외침·강조' },
  narration: { text: 'その日、すべてが変わった。', note: '가는 명조체 — 해설·내레이션, 말풍선 밖 평범한 글자, 네모 해설 상자' },
  handwriting: { text: 'こっそり食べちゃお', note: '손으로 쓴 듯한 글씨 — 혼잣말, 작게 덧붙인 말, 메모' },
  pop: { text: 'じゃーん!', note: '속이 비거나 그림자를 넣은 장식 글씨(팝 글씨) — 신나거나 장난스러운 강조' },
  angry: { text: 'ふざけんな!', note: '획 끝이 쐐기처럼 각진 굵은 붓·펜 글씨 — 거칠게 외치는 대사' },
  scared: { text: '一緒に遊ぼう…永遠に', note: '녹아내리거나 삭은 듯 획에 구멍이 난 글씨 — 공포 장면의 대사' },
  round: { text: 'わあ、すごい!', note: '획 끝이 둥글고 통통한 굵은 글씨 — 밝고 들뜬 대사' },
  brush: { text: '覚悟しろ!', note: '굵은 붓으로 눌러 쓴 듯한 글씨 — 힘주어 내지르는 대사, 서예풍 글' },
}

function SourceNote({ style }: { style: string }) {
  const source = SOURCE_NOTES[style]
  if (!source) return null
  return (
    <p className="source-note">
      <span className="tag">일본 원문</span>
      <img src={`jp-samples/${style}.png`} alt={source.text} lang="ja" height={20} />
      <span>{source.note}</span>
    </p>
  )
}

/** 고른 글꼴 파일이 없는 칸의 안내 — children은 지금 무엇으로 쓰는지. */
function LostFont({ children }: { children: ReactNode }) {
  return (
    <p className="source-note lost">
      <span>고른 글꼴 파일을 찾지 못했습니다. {children}</span>
    </p>
  )
}

const FONT_OFF = ':off:' // 따로 글꼴을 쓰지 않아 꺼진 글꼴 칸에 보이는 자리표 (Windows 파일 이름에 ':'는 못 쓴다)
const FROM_STANDARD = '따로 글꼴을 사용하지 않고 평범한 대사 글꼴에서 굵기만 조절하기'
const STYLE_OFF = '따로 글꼴을 사용하지 않고 평범한 대사처럼 쓰기'

/** 브라우저가 못 읽는 글꼴의 미리보기 — 서버가 식자와 같은 방법으로 그린 글자 모양을 글자색으로 칠한다.
 *  그림을 받지 못하면 fallback(글자 미리보기)을 그대로 보인다. */
function DrawnPreview(props: { file: string; sample: string; embolden?: number; scale?: number; slant?: boolean; fallback: ReactNode }) {
  const { file, sample, embolden, scale, slant, fallback } = props
  const params = new URLSearchParams({ text: sample, px: String(PREVIEW_PX * 2) })
  if (embolden) params.set('embolden', embolden.toFixed(1))
  if (scale && scale !== 1) params.set('scale', String(scale))
  const src = `/api/fonts/${encodeURIComponent(file)}/preview?${params}`
  const [size, setSize] = useState<{ src: string; w: number; h: number } | null>(null)
  // 막대를 끄는 동안 그림을 여러 장 부른다 — 앞 요청을 버리면 손을 뗄 때까지 예시가 그대로라, 도착한 것 가운데
  // 가장 나중에 부른 그림을 바로 보인다 (늦게 온 옛 그림이 새 그림을 덮지 않게 순번으로 거른다)
  const requested = useRef(0)
  const shown = useRef(0)
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])
  useEffect(() => {
    const order = ++requested.current
    const img = new Image()
    img.onload = () => {
      if (!alive.current || order < shown.current) return
      shown.current = order
      setSize({ src, w: img.naturalWidth / 2, h: img.naturalHeight / 2 })
    }
    img.onerror = () => {
      if (alive.current && order === requested.current) setSize(null)
    }
    img.src = src
  }, [src])
  if (!size) return fallback // 새 그림을 받는 동안은 앞 그림을 그대로 둔다 (막대를 끌 때 깜빡이지 않게)
  const mask = `url("${size.src}") left center / contain no-repeat`
  return (
    <div className="preview drawn" role="img" aria-label={sample}>
      <span style={{ width: size.w, height: size.h, WebkitMask: mask, mask, transform: slant ? SLANT : undefined }} />
    </div>
  )
}

/** 합성 굵기 값 이름 — 0은 더하지 않음, 나머지는 보통 합성 굵게(1)의 몇 배인지. */
function emboldenText(value: number, auto: boolean) {
  const text = value <= 0 ? '더하지 않음' : `${value.toFixed(1)}배`
  return auto ? `자동 (${text})` : text
}

function FontPreview(props: { file: string; sample: string; weight?: number; embolden?: number; scale?: number; slant?: boolean }) {
  const { file, sample, weight, embolden, scale, slant } = props
  const unreadable = useFontFace(file)
  const narrowed = !!file && !!scale && scale !== 1
  const text = (
    <div
      className="preview"
      style={{
        fontFamily: file ? `'${fontFamily(file)}', var(--font)` : undefined,
        fontWeight: weight || undefined,
        // 합성 굵게를 더해 그리는 굵은 대사 — 미리보기도 배율만큼 획에 테를 둘러 그만큼 굵게 보인다 (1 = 0.04em)
        WebkitTextStroke: embolden ? `${(0.04 * embolden).toFixed(3)}em currentColor` : undefined,
        // 장평 — 식자처럼 글자 폭만 좁혀 그린다 (서버가 주는 그 글씨체의 값, 왼쪽 기준)
        transform: narrowed ? `scaleX(${scale})` : undefined,
        transformOrigin: narrowed ? 'left center' : undefined,
      }}
    >
      {!file
        ? '글꼴을 고르세요'
        : slant
          ? [...sample].map((ch, i) => (
              // 식자처럼 글자마다 제자리에서 기울인다
              <span key={i} className="slant-ch" style={{ transform: SLANT }}>
                {ch}
              </span>
            ))
          : sample}
    </div>
  )
  return unreadable ? (
    <DrawnPreview file={file} sample={sample} embolden={embolden} scale={scale} slant={slant} fallback={text} />
  ) : (
    text
  )
}

/** 설정을 저장하고 저장됐는지 돌려준다 — 실패하면 까닭을 알림으로 보인다. */
type Save = (patch: Record<string, unknown>, quiet?: boolean) => Promise<boolean>

function makeSettingsRequests(read: () => Promise<Settings>, write: (patch: Record<string, unknown>) => Promise<Settings>) {
  let generation = 0
  let tail = Promise.resolve()
  return {
    generation: () => generation,
    async load() {
      const order = generation
      await tail
      if (order !== generation) return null
      try {
        const value = await read()
        return order === generation ? value : null
      } catch (error) {
        if (order !== generation) return null
        throw error
      }
    },
    save(patch: Record<string, unknown>) {
      ++generation
      const response = tail.then(() => write(patch))
      tail = response.then(() => undefined, () => undefined)
      return response
    },
  }
}

const LOAD_TIMEOUT = 20_000 // 이만큼 응답이 없으면 기다리지 않고 까닭을 보인다

// 저장하는 중에 설정 화면을 나갔다 다시 열어도 보낸 순서를 지킨다
const settingsRequests = makeSettingsRequests(
  () => api<Settings>('/api/settings', { signal: AbortSignal.timeout(LOAD_TIMEOUT) }),
  (patch) => put<Settings>('/api/settings', patch),
)

/** 막대 설정 — 끄는 동안은 값(draft)만 바꿔 미리보기가 따르고, 손을 멈추면 한 번 저장한다.
 *  저장 전에 화면을 떠나도 고른 값은 저장한다. reset은 기다리지 않고 바로 저장한다(자동·기본값으로). */
function useSliderSetting(key: string, save: Save) {
  const [draft, setDraft] = useState<number | null>(null)
  const timer = useRef<number | undefined>(undefined)
  const pending = useRef<number | null>(null)
  const revision = useRef(0)
  useEffect(
    () => () => {
      ++revision.current
      window.clearTimeout(timer.current)
      const value = pending.current
      pending.current = null
      if (value !== null) void save({ [key]: value }, true)
    },
    [key, save],
  )
  // 여러 설정을 한 번에 되돌리는 저장도 이 값을 쓴다
  const choose = (value: number | null) => {
    const order = ++revision.current
    window.clearTimeout(timer.current)
    pending.current = null
    setDraft(value)
    return (ok: boolean) => {
      if (ok && order === revision.current) setDraft(null)
    }
  }
  const change = (next: number) => {
    const settle = choose(next)
    pending.current = next
    timer.current = window.setTimeout(async () => {
      pending.current = null
      settle(await save({ [key]: next }))
    }, 500)
  }
  const reset = async (value: number | null) => {
    const settle = choose(value)
    settle(await save({ [key]: value }))
  }
  return { draft, change, reset, choose }
}

/** 맞닿은 말풍선 크기 예시 — 원문에서 크기가 다르게 판정된 두 말풍선이 고른 방식(작은 쪽·큰 쪽·보정 안 함)에 따라 어떻게 달라지는지 나란히 보인다. */
function PairSizePreview({ file, mode }: { file: string; mode: string }) {
  const unreadable = useFontFace(file)
  const fontFamilyValue = file && !unreadable ? `'${fontFamily(file)}', var(--font)` : undefined
  const smallSize = 12
  const largeSize = 16.5
  const leftSize = mode === 'large' ? largeSize : smallSize
  const rightSize = mode === 'small' ? smallSize : largeSize
  const rightStep = rightSize > 14 ? 20 : 15
  const accent = '#1b8fe0'
  const leftAccent = mode === 'small'
  const rightAccent = mode === 'large'
  const outLabel =
    mode === 'large' ? '번역 · 큰 쪽에 맞춤' : mode === 'none' ? '번역 · 보정 안 함 (각각 따로)' : '번역 · 작은 쪽에 맞춤 (기본)'
  return (
    <div className="pair-sample" aria-hidden="true">
      <div className="pair-card">
        <span className="pair-cap">원문 판정 크기</span>
        <svg className="pair-svg" viewBox="0 0 228 96" width="228" height="96">
          <g fill="none" strokeWidth="4">
            <ellipse cx="52" cy="56" rx="40" ry="26" stroke={leftAccent ? accent : '#111'} />
            <ellipse cx="150" cy="46" rx="68" ry="38" stroke={rightAccent ? accent : '#111'} />
          </g>
          <g fill="#fff">
            <ellipse cx="52" cy="56" rx="40" ry="26" />
            <ellipse cx="150" cy="46" rx="68" ry="38" />
          </g>
          <text x="48" y="56" textAnchor="middle" dominantBaseline="central" fill={leftAccent ? accent : '#111'} style={{ fontSize: `${smallSize}px` }}>
            うん…
          </text>
          <text x="152" y="36" textAnchor="middle" dominantBaseline="central" fill={rightAccent ? accent : '#111'} style={{ fontSize: `${largeSize}px` }}>
            今日は少し
            <tspan x="152" dy="20">肌寒いね。</tspan>
          </text>
        </svg>
      </div>
      <span className="pair-arrow">→</span>
      <div className="pair-card">
        <span className="pair-cap">{outLabel}</span>
        <svg className="pair-svg" viewBox="0 0 228 96" width="228" height="96">
          <g stroke="#111" strokeWidth="4" fill="none">
            <ellipse cx="52" cy="56" rx="40" ry="26" />
            <ellipse cx="150" cy="46" rx="68" ry="38" />
          </g>
          <g fill="#fff">
            <ellipse cx="52" cy="56" rx="40" ry="26" />
            <ellipse cx="150" cy="46" rx="68" ry="38" />
          </g>
          <text
            x="48"
            y="56"
            textAnchor="middle"
            dominantBaseline="central"
            fill="#111"
            style={{ fontFamily: fontFamilyValue, fontSize: `${leftSize}px` }}
          >
            응…
          </text>
          <text
            x="152"
            y={46 - rightStep / 2}
            textAnchor="middle"
            dominantBaseline="central"
            fill="#111"
            style={{ fontFamily: fontFamilyValue, fontSize: `${rightSize}px` }}
          >
            오늘 날씨가
            <tspan x="152" dy={rightStep}>꽤 쌀쌀하네.</tspan>
          </text>
        </svg>
      </div>
    </div>
  )
}

/** 말풍선 밖 글자 테두리 예시 — 스크린톤 위 검은 글자의 흰 테두리, 먹칠과 톤에 걸친 흰 글자의 검은 테두리.
 *  테두리는 글자 크기의 약 7%(식자의 기본 두께)에 배율을 곱해 그린다. */
function RimPreview({ file, value }: { file: string; value: number }) {
  const unreadable = useFontFace(file)
  const fontFamilyValue = file && !unreadable ? `'${fontFamily(file)}', var(--font)` : undefined
  const stroke = `${(0.14 * Math.max(0, value)).toFixed(3)}em` // 테는 획 양쪽으로 그려져 바깥에 보이는 건 절반
  return (
    <div className="rim-sample" aria-hidden="true">
      <span style={{ fontFamily: fontFamilyValue, WebkitTextStroke: `${stroke} #fff` }}>다음 날 아침.</span>
      <span className="ink" style={{ fontFamily: fontFamilyValue, WebkitTextStroke: `${stroke} #111` }}>
        그때였다.
      </span>
    </div>
  )
}

/** 말풍선 밖 글자 테두리 굵기 막대. */
function RimSetting(props: { rim: { value: number; max: number; step: number }; save: Save; file: string }) {
  const { rim, save, file } = props
  const slider = useSliderSetting('freeform_rim', save)
  const value = slider.draft ?? rim.value
  const change = slider.change
  const text = value <= 0 ? '없음' : Math.abs(value - 1) < 0.001 ? '기본' : `${value.toFixed(1)}배`
  return (
    <div className="setting-row rim">
      <div className="text">
        <b id="rim-label">말풍선 밖 글자 테두리 굵기</b>
        <span><Prose>말풍선 밖 글자에 두르는 테두리(검은 글자의 흰 테두리, 먹칠 위 흰 글자의 검은 테두리)의 굵기를 조절합니다. 기본값은 원문 테두리와 바탕에 맞춰 자동으로 정한 굵기입니다. 이미 번역한 책은 ‘글자만 다시 쓰기’를 해야 바뀝니다.</Prose></span>
        <RimPreview file={file} value={value} />
        <div className="embolden-bar">
          <span aria-hidden="true">없음</span>
          <input
            type="range"
            name="freeform-rim"
            min={0}
            max={rim.max}
            step={rim.step}
            value={value}
            list="rim-ticks"
            aria-labelledby="rim-label"
            aria-valuetext={text}
            onChange={(e) => change(Number(e.target.value))}
          />
          <datalist id="rim-ticks">
            <option value={1} />
          </datalist>
          <span aria-hidden="true">두 배</span>
        </div>
      </div>
      <div className="rim-side">
        <span className="num" aria-hidden="true">
          {text}
        </span>
        <button className="btn small" aria-pressed={Math.abs(value - 1) < 0.001} onClick={() => slider.reset(1)}>
          기본값으로
        </button>
      </div>
    </div>
  )
}

/** 말풍선 밖 글 맞춤 예시 — 고른 값으로 서버가 식자해 그린 그림. 막대를 끄는 동안 손이 잠깐 멈출 때마다 다시 부르고,
 *  가장 나중에 부른 그림만 보인다. 새 그림을 받는 동안은 앞 그림을 그대로 둔다. */
function useFreeformPreview(mode: string, shrink: number, widen: number) {
  const [preview, setPreview] = useState<FreeformPreview | null>(null)
  const requested = useRef(0)
  useEffect(() => {
    const order = ++requested.current
    const timer = window.setTimeout(() => {
      const params = new URLSearchParams({ mode, shrink: String(shrink), widen: widen.toFixed(1) })
      api<FreeformPreview>(`/api/settings/freeform-preview?${params}`)
        .then((data) => {
          if (order === requested.current) setPreview(data)
        })
        .catch(() => {})
    }, 150)
    return () => window.clearTimeout(timer)
  }, [mode, shrink, widen])
  return preview
}

/** 말풍선 밖 글이 원래 자리에 원문 크기로 안 들어갈 때 — 먼저 할 일(글자 줄이기·자리 넓히기), 줄이는 한도, 넓히는 한도와
 *  그 값으로 식자한 예시 그림. */
function FreeformFitSetting(props: {
  mode: NonNullable<Settings['freeform_fit_mode']>
  shrink: NonNullable<Settings['freeform_shrink_min']>
  widen: NonNullable<Settings['freeform_widen_max']>
  save: Save
}) {
  const { mode, shrink, widen, save } = props
  const shrinkSlider = useSliderSetting('freeform_shrink_min', save)
  const widenSlider = useSliderSetting('freeform_widen_max', save)
  const shrinkValue = shrinkSlider.draft ?? shrink.value
  const widenValue = widenSlider.draft ?? widen.value
  const preview = useFreeformPreview(mode.value, shrinkValue, widenValue)
  const shrinkFirst = mode.value === 'shrink'
  const widenText = widenValue <= 1 ? '넓히지 않음' : `원래 폭의 ${widenValue.toFixed(1)}배`
  const isDefault = mode.value === mode.default && shrinkValue === shrink.default && widenValue === widen.default
  const resetAll = async () => {
    const settleShrink = shrinkSlider.choose(shrink.default)
    const settleWiden = widenSlider.choose(widen.default)
    const ok = await save({ freeform_fit_mode: mode.default, freeform_shrink_min: shrink.default, freeform_widen_max: widen.default })
    settleShrink(ok)
    settleWiden(ok)
  }
  const widened = !!preview && preview.width_ratio > 1
  const outcome = !preview
    ? '예시 그림을 그리는 중…'
    : widened
      ? preview.size_percent >= 100
        ? `자리를 ${preview.width_ratio.toFixed(1)}배로 넓혀 원문 크기 그대로 썼습니다.`
        : `자리를 ${preview.width_ratio.toFixed(1)}배로 넓히고 글자를 원문의 ${preview.size_percent}% 크기로 줄였습니다.`
      : preview.size_percent < 100
        ? `자리는 그대로 두고 글자를 원문의 ${preview.size_percent}% 크기로 줄였습니다.`
        : '원문 크기 그대로 들어갔습니다.'
  return (
    <div className="setting-row fit">
      <div className="text">
        <b>말풍선 밖 글이 원문 자리보다 길 때</b>
        <span><Prose>번역한 글이 원문 자리에 다 들어가지 않으면 글자를 줄이거나 자리를 넓혀서 넣습니다.</Prose></span>
        <figure className="fit-sample">
          <div className="fit-pair">
            <div className="fit-shot">
              <span className="fit-tag">원문</span>
              <img src="jp-samples/fit-source.png" width={420} height={360} alt="예시 원문: 좁고 긴 자리에 세로로 쓴 일본어 해설" />
            </div>
            <div className="fit-shot">
              <span className="fit-tag">지금 설정으로 쓴 번역</span>
              {preview ? (
                <img src={preview.image} width={420} height={360} alt={`예시 번역: ${outcome}`} />
              ) : (
                <div className="fit-sample-blank" aria-hidden="true" />
              )}
            </div>
          </div>
          <figcaption>
            <span className="fit-key dashed">원문이 있던 자리</span>
            {widened && <span className="fit-key solid">넓힌 자리</span>}
            <span aria-live="polite">{outcome}</span>
          </figcaption>
        </figure>
        <div className="fit-mode">
          <label htmlFor="freeform-fit-mode">먼저 시도할 방법</label>
          <select
            id="freeform-fit-mode"
            name="freeform-fit-mode"
            className="select"
            value={mode.value}
            onChange={(e) => save({ freeform_fit_mode: e.target.value })}
          >
            {mode.choices.map((choice) => (
              <option key={choice.id} value={choice.id}>
                {choice.label}
                {choice.id === mode.default ? ' (기본)' : ''}
              </option>
            ))}
          </select>
        </div>
        {shrinkFirst && (
          <div className="fit-limit">
            <span id="fit-shrink-label" className="label">
              글자는 여기까지만 줄이기 <span className="num">원문 크기의 {shrinkValue}%</span>
            </span>
            <div className="embolden-bar">
              <span aria-hidden="true">{shrink.range[0]}%</span>
              <input
                type="range"
                name="freeform-shrink-min"
                min={shrink.range[0]}
                max={shrink.range[1]}
                step={shrink.step}
                value={shrinkValue}
                list="fit-shrink-ticks"
                aria-labelledby="fit-shrink-label"
                aria-valuetext={`원문 크기의 ${shrinkValue}%`}
                onChange={(e) => shrinkSlider.change(Number(e.target.value))}
              />
              <datalist id="fit-shrink-ticks">
                <option value={shrink.default} />
              </datalist>
              <span aria-hidden="true">줄이지 않음</span>
            </div>
            <p className="hint"><Prose>이보다 더 줄여야 들어가면 자리를 넓힙니다.</Prose></p>
          </div>
        )}
        <div className="fit-limit">
          <span id="fit-widen-label" className="label">
            자리는 여기까지만 넓히기 <span className="num">{widenText}</span>
          </span>
          <div className="embolden-bar">
            <span aria-hidden="true">넓히지 않음</span>
            <input
              type="range"
              name="freeform-widen-max"
              min={widen.range[0]}
              max={widen.range[1]}
              step={widen.step}
              value={widenValue}
              aria-labelledby="fit-widen-label"
              aria-valuetext={widenText}
              onChange={(e) => widenSlider.change(Number(e.target.value))}
            />
            <span aria-hidden="true">{widen.range[1]}배</span>
          </div>
          <p className="hint"><Prose>
            {widenValue <= 1
              ? '자리는 넓히지 않고 글자만 줄입니다.'
              : '칸 테두리나 옆 글에 닿으면 거기서 멈춥니다. 다 넓혀도 안 들어가면 글자를 더 줄입니다.'}
          </Prose></p>
        </div>
        <p className="hint"><Prose>이미 번역한 쪽은 ‘글자만 다시 쓰기’를 해야 바뀝니다.</Prose></p>
      </div>
      <div className="rim-side">
        <button className="btn small" aria-pressed={isDefault} onClick={resetAll}>
          기본값으로
        </button>
      </div>
    </div>
  )
}

// 삭제를 되돌리는 알림은 사전을 떠난 뒤에도 남는다 — 다시 열어 둔 목록이 있으면 그 목록에 보인다
let showTerms: ((terms: DictionaryEntry[]) => void) | null = null

/** 사전 — 번역할 원문에 여기 원문이 나오면 그 표기를 그대로 쓴다(모든 책). 넣고 지우면 다음 번역부터 따른다. */
function DictionarySetting() {
  const { toast } = useApp()
  const [terms, setTerms] = useState<DictionaryEntry[] | null>(null)
  const [loadError, setLoadError] = useState('')
  const [loading, setLoading] = useState(false)
  const listRef = useRef<HTMLDivElement>(null)
  const [source, setSource] = useState('')
  const [target, setTarget] = useState('')
  const [saving, setSaving] = useState(false)
  const show = useCallback((latest: DictionaryEntry[]) => {
    setTerms(latest)
    setLoadError('')
  }, [])
  const load = useCallback(async () => {
    setLoading(true)
    try {
      const data = await api<{ terms: DictionaryEntry[] }>('/api/dictionary', { signal: AbortSignal.timeout(LOAD_TIMEOUT) })
      show(data.terms)
    } catch (err) {
      setLoadError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [show])
  useEffect(() => {
    showTerms = show
    load()
    return () => {
      showTerms = null
    }
  }, [load, show])
  const known = terms?.find((term) => term.source === source.replace(/\s+/g, ''))
  const add = async (e: FormEvent) => {
    e.preventDefault()
    if (!source.trim() || !target.trim()) return
    setSaving(true)
    try {
      const data = await post<DictionaryAdd>('/api/dictionary', { source, target })
      show(data.terms)
      setSource('')
      setTarget('')
      toast(`사전에 추가했습니다 (${data.source} → ${data.target}). 다음 번역부터 적용됩니다.`)
    } catch (err) {
      toast((err as Error).message, 'error')
    } finally {
      setSaving(false)
    }
  }
  const restore = async (entry: DictionaryEntry) => {
    try {
      const data = await post<DictionaryAdd>('/api/dictionary', entry)
      showTerms?.(data.terms)
      toast(`사전에 다시 넣었습니다 (${data.source} → ${data.target}).`)
    } catch (err) {
      toast(`되돌리지 못했습니다 (${entry.source} → ${entry.target}). ${(err as Error).message}`, 'error')
    }
  }
  const remove = async (entry: DictionaryEntry, at: number) => {
    try {
      const data = await api<{ terms: DictionaryEntry[] }>('/api/dictionary', { method: 'DELETE', body: JSON.stringify({ source: entry.source }) })
      flushSync(() => show(data.terms))
      // 지운 줄에 있던 초점은 그 자리에 올라온 줄로
      const buttons = listRef.current?.querySelectorAll('button')
      buttons?.[Math.min(at, buttons.length - 1)]?.focus()
      toast(`사전에서 삭제했습니다 (${entry.source} → ${entry.target}).`, 'info', { label: '되돌리기', run: () => restore(entry) })
    } catch (err) {
      toast((err as Error).message, 'error')
    }
  }
  return (
    <section className="panel" aria-labelledby="s-dictionary">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        <h2 id="s-dictionary">사전</h2>
        <p className="lead"><Prose>
          이름이나 용어를 어떻게 번역할지 정해 두는 곳입니다. 여기에 등록한 원문은 모든 책에서 정해 둔 표기로 번역합니다.
          읽기 화면의 ‘고치기’에서 원문을 드래그해 바로 추가할 수도 있고, 여기서 직접 추가해도 됩니다. 삭제해도 이미 번역한 대사는
          바뀌지 않습니다.
        </Prose></p>
      </div>
      <form className="term-row term-add" onSubmit={add}>
        <input
          className="input"
          name="dictionary-source"
          lang="ja"
          aria-label="원문"
          placeholder="원문 (예: ボンド)"
          value={source}
          maxLength={40}
          autoComplete="off"
          onChange={(e) => setSource(e.target.value)}
        />
        <input
          className="input"
          name="dictionary-target"
          aria-label="표기"
          placeholder={known ? `지금 표기: ${known.target}` : '표기 (예: 본도)'}
          value={target}
          maxLength={30}
          autoComplete="off"
          onChange={(e) => setTarget(e.target.value)}
        />
        <button className="btn small primary" type="submit" disabled={saving || !source.trim() || !target.trim()}>
          {known ? '변경' : '추가'}
        </button>
      </form>
      {loadError ? (
        <div className="notice error" role="alert">
          <AlertIcon />
          <span className="grow">{loadError}</span>
          <button className="btn small" onClick={load} aria-disabled={loading}>
            {loading && <span className="spinner" aria-hidden="true" />}
            다시 시도
          </button>
        </div>
      ) : terms === null ? (
        <p className="lead" role="status"><Prose>불러오는 중…</Prose></p>
      ) : terms.length === 0 ? (
        <p className="lead"><Prose>등록한 항목이 없습니다.</Prose></p>
      ) : (
        <div className="terms-list" ref={listRef}>
          {terms.map((term, at) => (
            <div key={term.source} className="term-row">
              <span className="source" lang="ja">
                {term.source}
              </span>
              <span>{term.target}</span>
              <button className="btn small" aria-label={`${term.source} 삭제`} onClick={() => remove(term, at)}>
                삭제
              </button>
            </div>
          ))}
        </div>
      )}
    </section>
  )
}

type Guide = NonNullable<Settings['translation_guide']>

// 고쳐 쓰다 만 번역 지침 — 다른 설정 영역이나 화면에 다녀오거나 새로 고쳐도 남게 이 탭에 적어 둔다
const GUIDE_DRAFT_KEY = 'settings.guideDraft'

function keptGuideDraft(): string | null {
  try {
    return sessionStorage.getItem(GUIDE_DRAFT_KEY)
  } catch {
    return null
  }
}

function keepGuideDraft(draft: string | null) {
  try {
    if (draft === null) sessionStorage.removeItem(GUIDE_DRAFT_KEY)
    else sessionStorage.setItem(GUIDE_DRAFT_KEY, draft)
  } catch {
    // 적어 두지 못해도 이 영역에 머무는 동안은 그대로 보인다
  }
}

/** 번역 지침 편집 칸 — 고친 글은 '저장'을 눌러야 저장하고, 기본 지침으로 되돌릴 때는 한 번 묻는다. */
function sameGuide(a: string, b: string) {
  const normalized = (value: string) => value.replace(/\r\n/g, '\n').trim()
  return normalized(a) === normalized(b)
}

function acceptGuideDraft(draft: { text: string; dirty: boolean }, saved: string) {
  return !draft.dirty || sameGuide(draft.text, saved)
    ? { text: saved, dirty: false }
    : draft
}

function GuideSetting(props: { guide: Guide; save: Save }) {
  const { guide, save } = props
  const [draft, setDraft] = useState(() => keptGuideDraft() ?? guide.value)
  const [asking, setAsking] = useState(false)
  // 저장된 지침이 바뀌면(저장·기본값으로 되돌리기) 칸을 그 글로 맞추고 적어 둔 것을 지운다
  const saved = useRef(guide.value)
  const edited = useRef({ text: draft, dirty: !sameGuide(draft, guide.value) })
  useEffect(() => {
    if (saved.current === guide.value) return
    saved.current = guide.value
    const next = acceptGuideDraft(edited.current, guide.value)
    edited.current = next
    setDraft(next.text)
    keepGuideDraft(next.dirty ? next.text : null)
  }, [guide.value])
  const edit = (text: string, discard = false) => {
    edited.current = { text, dirty: !discard }
    setDraft(text)
    keepGuideDraft(sameGuide(text, guide.value) ? null : text)
  }
  const changed = !sameGuide(draft, guide.value)
  const tooLong = draft.length > guide.max
  const state = changed ? '저장하지 않은 수정 내용이 있습니다' : guide.custom ? '수정한 지침으로 번역합니다' : '기본 지침으로 번역합니다'
  const reset = async () => {
    setAsking(false)
    edit(guide.default)
    await save({ translation_guide: '' })
  }
  return (
    <section className="panel" aria-labelledby="s-guide">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        <h2 id="s-guide">번역 지침</h2>
        <p className="lead"><Prose>
          번역 AI에게 말투·호칭·이름 표기·문장 다듬는 방식을 알려 주는 글입니다. 수정하고 저장하면 다음 번역부터 적용됩니다.
          빠짐없이 번역하기, 효과음은 원문 그대로 두기, 사전 표기 지키기 같은 기본 규칙은 자동으로 함께 전달되니 여기에 쓰지 않아도 됩니다.
        </Prose></p>
      </div>
      <textarea
        className="guide-text"
        name="translation-guide"
        aria-labelledby="s-guide"
        spellCheck={false}
        value={draft}
        onChange={(e) => edit(e.target.value)}
      />
      <div className="guide-foot">
        <span aria-live="polite">
          {state} · {draft.length.toLocaleString()}자
          {tooLong && <b className="error-text"> — {guide.max.toLocaleString()}자까지 쓸 수 있습니다</b>}
        </span>
        <span className="grow" />
        {changed && (
          <button className="btn small" onClick={() => edit(guide.value, true)}>
            수정 취소
          </button>
        )}
        <button className="btn small" disabled={!guide.custom} onClick={() => setAsking(true)}>
          기본 지침으로
        </button>
        <button className="btn small primary" disabled={!changed || tooLong} onClick={() => save({ translation_guide: draft })}>
          저장
        </button>
      </div>
      {asking && (
        <ConfirmDialog
          title="기본 지침으로 되돌릴까요?"
          body="수정한 지침은 삭제되고, 기본 지침으로 번역합니다."
          confirmLabel="되돌리기"
          danger
          onCancel={() => setAsking(false)}
          onConfirm={reset}
        />
      )}
    </section>
  )
}

/** 고른 번역 AI의 연결 상태 — 설치하고 로그인하는 단추가 있다. 자동이면 지금 쓰는 AI, 쓸 수 있는 것이 없으면 모두 보인다.
 *  onChange는 연결 상태를 새로 확인한 것을 알린다 (자동이면 쓰는 AI가 바뀔 수 있다). */
function TranslationConnection({ choice, active, onChange }: { choice: string; active: string | null; onChange: () => void }) {
  const { toast } = useApp()
  const connection = useAiConnection((ai) => {
    toast(`${ai.service}에 연결했습니다.`)
    onChange()
  }, onChange)
  const { status, error } = connection
  const chosen = choice === 'auto' ? active : choice
  const lost = choice === 'auto' && status?.backends.find((ai) => ai.id === active)?.login === false
  const shown = status?.backends.filter((ai) => !chosen || lost || ai.id === chosen || ai.id === status.connecting?.id) ?? []
  return (
    <>
      <ConnectionError connection={connection} />
      {!status && !error && <p role="status" className="help">연결 상태를 불러오는 중…</p>}
      {shown.length > 0 && (
        <div className="ai-list">
          {shown.map((ai) => (
            <AiRow key={ai.id} ai={ai} connection={connection}>
              {shown.length === 1 && <CheckButton connection={connection} />}
            </AiRow>
          ))}
          {shown.length > 1 && (
            <div className="setting-row ai-foot">
              <div className="text">
                <span>하나만 연결하면 번역할 수 있습니다.</span>
              </div>
              <CheckButton connection={connection} />
            </div>
          )}
        </div>
      )}
      {shown.some((ai) => !ai.login) && <ManualConnect list={shown} />}
    </>
  )
}

/** 설정 영역 — 주소 #/settings/영역 으로 한 영역씩 연다. */
const AREAS = [
  { id: 'translate', label: '번역' },
  { id: 'guide', label: '번역 지침' },
  { id: 'dictionary', label: '사전' },
  { id: 'fonts', label: '글꼴' },
  { id: 'typesetting', label: '글자 쓰기' },
  { id: 'computer', label: '컴퓨터' },
] as const

export function SettingsScreen({ area }: { area: string }) {
  const { toast, system, refreshSystem, job } = useApp()
  const [settings, setSettings] = useState<Settings | null>(null)
  const [loading, setLoading] = useState(false)
  const [loadError, setLoadError] = useState('')
  const [modelsError, setModelsError] = useState('')
  const readOrder = useRef(0)
  const visit = useRef(0)
  const visible = useRef(false)
  const pathOrder = useRef(0)
  const [editPath, setEditPath] = useState(false)
  const [path, setPath] = useState('')
  const current = AREAS.find((a) => a.id === area) ?? AREAS[0]
  useDocumentTitle(`${current.label} 설정`)

  const load = useCallback(async () => {
    const order = ++readOrder.current
    const generation = settingsRequests.generation()
    const current = () => visible.current && order === readOrder.current && generation === settingsRequests.generation()
    setLoading(true)
    try {
      const value = await settingsRequests.load()
      if (value !== null && current()) {
        setSettings(value)
        setLoadError('')
      }
    } catch (e) {
      if (current()) setLoadError((e as Error).message)
    } finally {
      if (order === readOrder.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    visible.current = true
    load()
    // 글꼴 폴더에 파일을 넣고 돌아오면 목록을 새로 읽는다
    const onFocus = () => document.visibilityState === 'visible' && load()
    window.addEventListener('focus', onFocus)
    return () => {
      visible.current = false
      ++readOrder.current
      ++visit.current
      window.removeEventListener('focus', onFocus)
    }
  }, [load])

  const working = useRef(false) // 도는 작업이 있는지 — 있으면 바꾼 설정은 그 작업이 끝난 뒤부터 쓴다
  working.current = job?.status === 'running'
  const save = useCallback<Save>(
    async (patch, quiet) => {
      const owner = visit.current
      try {
        const value = await settingsRequests.save(patch)
        if (visible.current && owner === visit.current) setSettings(value)
        if (!quiet) toast(working.current ? '저장했습니다. 지금 작업이 끝난 뒤 다음 책부터 적용됩니다.' : '저장했습니다. 다음 작업부터 적용됩니다.')
        return true
      } catch (e) {
        toast((e as Error).message, 'error')
        return false
      }
    },
    [toast],
  )

  // 번역 AI의 모델 목록은 몇 초 걸릴 수 있어 설정과 따로 받는다 — 받는 동안에도 다른 설정은 바로 쓸 수 있다
  const [askingAgain, setAskingAgain] = useState(false) // 읽지 못한 목록을 다시 읽는 중
  const modelsMissing = askingAgain || !!settings?.translation_backends.some((b) => !b.ready)
  useEffect(() => {
    if (!modelsMissing) setModelsError('')
    if (!modelsMissing || modelsError) return
    let shown = true
    api<Pick<Settings, 'translation_backends'>>(`/api/settings/translation-backends${askingAgain ? '?again=true' : ''}`)
      .then((lists) => shown && setSettings((before) => before && { ...before, ...lists }))
      .catch((e) => shown && setModelsError((e as Error).message))
      .finally(() => shown && setAskingAgain(false))
    return () => {
      shown = false
    }
  }, [modelsMissing, modelsError, askingAgain])

  const emboldenSlider = useSliderSetting('bold_embolden', save)
  const widthSlider = useSliderSetting('dialogue_width', save)
  // 중간 굵기 대사의 체크를 풀고 아직 글꼴을 고르지 않은 동안 — 고르기 전에는 저장하지 않는다
  const [pickingMiddle, setPickingMiddle] = useState(false)

  const loadFailure = loadError ? (
    <div className={settings ? 'notice warning' : 'notice error'} role={settings ? 'status' : 'alert'}>
      <AlertIcon />
      <span className="grow">
        {settings ? '설정을 새로 받지 못했습니다. 앞서 받은 값을 보여 주고 있습니다.' : '설정을 불러오지 못했습니다.'} {loadError}
      </span>
      <button className="btn small" onClick={load} aria-disabled={loading}>
        {loading && <span className="spinner" aria-hidden="true" />}
        다시 시도
      </button>
    </div>
  ) : null
  const heading = <h1>설정</h1>
  if (!settings) {
    return (
      <div className="settings">
        <header>{heading}</header>
        {loadFailure ?? <p role="status" style={{ color: 'var(--tone)' }}>불러오는 중…</p>}
      </div>
    )
  }

  const openFontFolder = async () => {
    try {
      await post('/api/fonts/open')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  const savePath = async (event: FormEvent) => {
    event.preventDefault()
    const order = ++pathOrder.current
    const owner = visit.current
    if (!(await save({ agy_path: path }))) return // 저장하지 못하면 적던 경로가 남게 칸을 열어 둔다
    if (visible.current && owner === visit.current && order === pathOrder.current) setEditPath(false)
    refreshSystem()
  }

  const fonts = settings.fonts
  // 글꼴 폴더의 파일은 파일 이름으로, 윈도우에 설치된 글꼴은 글꼴 이름으로 보인다
  const fontName = (file: string) => {
    const label = settings.font_labels?.[file]
    return label ? `${label} (윈도우 글꼴)` : file.replace(/\.(ttf|otf|ttc)$/i, '')
  }
  const lostOption = (file: string) => <option value={file}>파일 없음: {fontName(file)}</option>
  const fontOf = (style: string) => fonts.find((f) => f.style === style)?.file ?? ''
  const bold = settings.bold_font
  const embolden = settings.bold_embolden
  const emboldenAuto = embolden.auto && emboldenSlider.draft === null
  const emboldenValue = emboldenSlider.draft ?? embolden.value
  const fromStandard = settings.bold_from_standard // 서버가 이 값을 주지 않으면 체크 칸을 숨긴다
  const middle = settings.middle_font // 서버가 이 값을 주지 않으면 중간 굵기 대사 줄을 숨긴다
  // 중간 굵기 대사를 따로 글꼴 없이 평범한 대사 글꼴로 쓰는지 — 고른 글꼴이 없고, 고르려고 체크를 푼 것도 아닐 때
  const middlePlain = !!middle && !middle.choice && !middle.lost && !pickingMiddle
  // 평범한 대사 글꼴에 굵기를 더해 그리는 중간 굵기 대사는 굵은 대사 두께를 서버가 준 몫(share)만큼 따라간다 — 막대를 끄는 동안은 미리보기도 그만큼
  const middleEmbolden = !middle
    ? 0
    : middle.synthetic
      ? Math.min(embolden.max, Math.max(0, middle.embolden + (emboldenValue - embolden.value) * (middle.share ?? 0.5)))
      : middle.embolden
  const width = settings.dialogue_width
  // 장평 막대를 끄는 동안은 대사 미리보기도 그 폭으로 (놓으면 서버가 주는 값)
  const widthScale = (saved?: number) => (widthSlider.draft !== null ? widthSlider.draft / 100 : saved)
  // 해설 글꼴로 쓰는 글자(말풍선 밖 평문 포함) — 스위치를 켜면 평범한 대사 글꼴
  const narrationFile = fontOf(settings.narration_as_standard ? 'standard' : 'narration')
  const narrationSample = fonts.find((f) => f.style === 'narration')?.sample ?? '그날, 모든 것이 바뀌었다.'
  // 모델·생각 깊이를 보여 줄 CLI — 자동이면 지금 실제로 쓰는 것
  const targetId = settings.translation_backend === 'auto' ? settings.translation_active : settings.translation_backend
  const target = settings.translation_backends.find((b) => b.id === targetId) ?? null
  const modelId = target ? settings.translation_models[target.id] ?? '' : ''
  const modelKnown = !!target?.models.some((m) => m.id === modelId) // 목록을 아직 못 받았거나 목록에서 빠진 모델이면 false
  const modelGone = !!target?.ready && !target.failed && !modelKnown
  const model = target?.models.find((m) => m.id === modelId) ?? target?.models[0]
  const efforts = model?.efforts ?? target?.efforts ?? []
  const effortDefault = settings.translation_effort_default
  const effortId = target ? settings.translation_efforts[target.id] ?? effortDefault : effortDefault
  const effortName = (id: string) => EFFORT_LABELS[id] ?? efforts.find((e) => e.id === id)?.label ?? id
  const showAgyPath = settings.translation_backend === 'antigravity' || targetId === 'antigravity'

  return (
    <div className="settings">
      <header>
        {heading}
        <p><Prose>
          바꾸면 바로 저장되고 다음 작업부터 적용됩니다. 번역 지침은 ‘저장’을 눌러야 저장됩니다. 여기에 없는 값은 여러 작품으로
          시험해서 정해 두었습니다.
        </Prose></p>
      </header>
      <nav className="settings-nav" aria-label="설정 영역">
        {AREAS.map((a) => (
          <a key={a.id} href={`#/settings/${a.id}`} aria-current={a.id === current.id ? 'page' : undefined}>
            {a.label}
          </a>
        ))}
      </nav>
      <div className="settings-body">
        {loadFailure}
        {settings.notices
          .filter((notice) => !notice.settings || notice.settings === current.id)
          .map((notice) => (
            <div key={notice.message} className="notice warning" role="status">
              <AlertIcon />
              <span className="grow">{notice.message}</span>
            </div>
          ))}
        {job?.status === 'running' && (
          <div className="notice info">
            <AlertIcon />
            <span className="grow">
              ‘{job.title}’ 작업 중입니다. 지금 바꾸는 설정은 이 작업에는 쓰지 않고, 다음 책부터 적용됩니다.
            </span>
          </div>
        )}

        {current.id === 'translate' && (
          <section className="panel" aria-labelledby="s-translate">
            <h2 id="s-translate">번역</h2>
            <TranslationConnection
              choice={settings.translation_backend}
              active={settings.translation_active}
              onChange={() => {
                load()
                refreshSystem()
              }}
            />
            <div className="divider" />
            <div className="choice">
              <label htmlFor="translation-backend">
                번역에 쓸 AI
              </label>
              <select
                id="translation-backend"
                name="translation-backend"
                className="select"
                style={{ alignSelf: 'flex-start', minWidth: 240 }}
                value={settings.translation_backend}
                onChange={(e) => save({ translation_backend: e.target.value }).then(refreshSystem)}
              >
                {settings.translation_choices.map((choice) => {
                  const backend = settings.translation_backends.find((b) => b.id === choice.id)
                  return (
                    <option key={choice.id} value={choice.id}>
                      {choice.label}
                      {backend && !backend.found ? ' (설치 안 됨)' : ''}
                    </option>
                  )
                })}
              </select>
              {target && (
                <>
                  <label htmlFor="translation-model">
                    모델
                  </label>
                  <select
                    id="translation-model"
                    name="translation-model"
                    className="select"
                    style={{ alignSelf: 'flex-start', minWidth: 240 }}
                    value={modelId}
                    disabled={!target.ready}
                    aria-describedby={target.ready && !target.failed && !modelGone ? undefined : 'translation-model-state'}
                    onChange={(e) => save({ translation_models: { [target.id]: e.target.value } })}
                  >
                    {!modelKnown && <option value={modelId}>{modelId || '기본 모델'}</option>}
                    {target.models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id === '' ? '기본 모델' : m.label}
                      </option>
                    ))}
                  </select>
                  {(!target.ready || target.failed || modelGone) && (
                    <span className={`help models-state${target.failed || modelGone ? ' warn' : ''}`} id="translation-model-state" role="status">
                      {target.failed ? (
                        <>
                          모델 목록을 읽지 못해 기본 모델만 고를 수 있습니다. 인터넷 연결과 {target.label} 로그인을 확인하세요.
                          <button
                            className="btn small"
                            onClick={() => {
                              setModelsError('')
                              setAskingAgain(true)
                            }}
                            aria-disabled={askingAgain}
                          >
                            {askingAgain && <span className="spinner" aria-hidden="true" />}
                            다시 시도
                          </button>
                        </>
                      ) : modelGone ? (
                        <Prose>고른 모델이 지금 쓸 수 있는 모델 목록에 없습니다. 번역이 되지 않으면 다른 모델을 고르세요.</Prose>
                      ) : modelsError ? (
                        <>
                          모델 목록을 불러오지 못했습니다. {modelsError}
                          <button className="btn small" onClick={() => setModelsError('')}>
                            다시 시도
                          </button>
                        </>
                      ) : (
                        <>
                          <span className="spinner" aria-hidden="true" />
                          모델 목록을 불러오는 중…
                        </>
                      )}
                    </span>
                  )}
                </>
              )}
              {target && efforts.length > 0 && (
                <>
                  <label htmlFor="translation-effort">
                    생각 깊이
                  </label>
                  <select
                    id="translation-effort"
                    name="translation-effort"
                    className="select"
                    style={{ alignSelf: 'flex-start', minWidth: 240 }}
                    value={effortId}
                    onChange={(e) => save({ translation_efforts: { [target.id]: e.target.value } })}
                  >
                    {efforts.map((effort) => (
                      <option key={effort.id} value={effort.id}>
                        {effortName(effort.id)}
                        {effort.id === effortDefault ? ' (권장)' : ''}
                      </option>
                    ))}
                  </select>
                  <span className="help"><Prose>
                    깊을수록 번역에 시간을 더 들입니다. ‘{effortName(effortDefault)}’{objectParticle(effortName(effortDefault))} 권장합니다.
                    {!['low', 'medium'].includes(effortDefault) && efforts.some((e) => e.id === 'medium') ? ' 빨리 끝내려면 ‘보통’으로 낮추세요.' : ''}
                  </Prose></span>
                </>
              )}
              {!target && settings.translation_backend === 'auto' && (
                <span className="help"><Prose>AI를 연결하면 여기서 모델과 생각 깊이를 고를 수 있습니다.</Prose></span>
              )}
            </div>
            {showAgyPath && (
            <div className="setting-row" style={{ alignItems: 'flex-start' }}>
              <div className="text">
                <b>Antigravity CLI 위치</b>
                <span style={{ overflowWrap: 'anywhere' }}>
                  {!system?.agy_path
                    ? '자동으로 찾습니다'
                    : system.agy_path === settings.agy_path
                      ? system.agy_path
                      : `${system.agy_path} (자동으로 찾음)`}
                </span>
              </div>
              {!editPath && (
                <button className="link" onClick={() => { ++pathOrder.current; setPath(settings.agy_path); setEditPath(true) }}>
                  위치 직접 입력
                </button>
              )}
            </div>
            )}
            {showAgyPath && editPath && (
              <form className="field" onSubmit={savePath}>
                <label htmlFor="agy-path">agy.exe 전체 경로 (비우면 자동으로 찾습니다)</label>
                <div className="row">
                  <input id="agy-path" name="agy-path" className="input" value={path} onChange={(e) => { ++pathOrder.current; setPath(e.target.value) }} placeholder="C:\Users\…\AppData\Local\agy\bin\agy.exe" spellCheck={false} autoComplete="off" />
                  <button className="btn" type="submit">저장</button>
                  <button className="btn ghost" type="button" onClick={() => { ++pathOrder.current; setEditPath(false) }}>취소</button>
                </div>
              </form>
            )}
            <div className="divider" />
            <div className="choice">
              <label htmlFor="sessions">
                번역 동시 진행
              </label>
              <select
                id="sessions"
                name="sessions"
                className="select"
                style={{ alignSelf: 'flex-start', minWidth: 180 }}
                value={settings.sessions}
                onChange={(e) => save({ sessions: Number(e.target.value) })}
              >
                {Array.from({ length: settings.sessions_range[1] - settings.sessions_range[0] + 1 }, (_, i) => settings.sessions_range[0] + i).map((n) => (
                  <option key={n} value={n}>
                    {n}묶음{n === settings.sessions_default ? ' (권장)' : ''}
                  </option>
                ))}
              </select>
              <span className="help"><Prose>
                쪽을 읽는 동안 번역도 함께 진행합니다. 번역이 밀리면 여러 묶음을 동시에 요청합니다. 많을수록 빠르지만 사용량 한도에 더 빨리 도달할 수 있습니다.
              </Prose></span>
            </div>
            <div className="divider" />
            <div className="setting-row">
              <div className="text">
                <b id="fit-label">좁은 말풍선은 한 번 더 짧게 번역하기</b>
                <span><Prose>글자가 너무 작아지거나 단어가 두 줄로 나뉘는 말풍선만 번역 AI에 더 짧은 번역을 한 번 더 요청합니다. 그런 말풍선이 조금 줄어들지만, 20쪽짜리 한 화에 15초쯤 더 걸립니다. 이미 번역한 책은 ‘처음부터 다시 번역’해야 바뀝니다.</Prose></span>
              </div>
              <button className="switch" role="switch" aria-checked={settings.fit_translation} aria-labelledby="fit-label" onClick={() => save({ fit_translation: !settings.fit_translation })}>
                <span />
              </button>
            </div>
            {settings.polish_translation !== undefined && (
              <>
                <div className="divider" />
                <div className="setting-row">
                  <div className="text">
                    <b id="polish-label">번역을 한 번 더 다듬기</b>
                    <span><Prose>
                      번역이 끝난 뒤 번역 AI가 한 번 더 읽고, 일본어를 그대로 옮긴 듯 어색한 대사만 골라 자연스러운 한국어로 고칩니다.
                      100줄 중 4줄쯤 바뀌고, 번역 사용량이 절반가량 더 들며 한 화에 10~15초쯤 더 걸립니다. 다음 번역부터 적용됩니다.
                    </Prose></span>
                  </div>
                  <button className="switch" role="switch" aria-checked={settings.polish_translation} aria-labelledby="polish-label" onClick={() => save({ polish_translation: !settings.polish_translation })}>
                    <span />
                  </button>
                </div>
              </>
            )}
            {settings.translate_sfx !== undefined && (
              <>
                <div className="divider" />
                <div className="setting-row">
                  <div className="text">
                    <b id="sfx-label">효과음도 번역하기</b>
                    <span><Prose>
                      아직 실험적 기능입니다. 효과음·의태어(두근두근, 꽉 같은 글자)도 한국어로 바꿉니다. 다만 효과음을 전부
                      찾아내지는 못해서, 큰 효과음은 원문 그대로 남고 작은 효과음도 일부는 빠질 수 있습니다. 이미 번역한 책은
                      ‘처음부터 다시 번역’해야 바뀝니다.
                    </Prose></span>
                  </div>
                  <button className="switch" role="switch" aria-checked={settings.translate_sfx} aria-labelledby="sfx-label" onClick={() => save({ translate_sfx: !settings.translate_sfx })}>
                    <span />
                  </button>
                </div>
              </>
            )}
            {settings.artwork_filter && (
              <>
                <div className="divider" />
                <div className="choice">
                  <label htmlFor="artwork-filter">
                    글자로 잘못 인식한 그림 거르기
                  </label>
                  <select
                    id="artwork-filter"
                    name="artwork-filter"
                    className="select"
                    style={{ alignSelf: 'flex-start', minWidth: 180 }}
                    value={settings.artwork_filter.value}
                    onChange={(e) => save({ artwork_filter: e.target.value })}
                  >
                    {settings.artwork_filter.choices.map((choice) => (
                      <option key={choice.id} value={choice.id}>
                        {choice.label}
                        {choice.id === settings.artwork_filter?.default ? ' (권장)' : ''}
                      </option>
                    ))}
                  </select>
                  <span className="help"><Prose>
                    그림의 선이나 낙서, 효과음 표시를 글자로 잘못 인식하면 그 자리를 지우고 엉뚱한 번역을 넣게 됩니다. 강할수록 많이
                    걸러 내지만 작은 글자도 가끔 함께 빠집니다. 이미 번역한 책은 처음부터 다시 번역해야 바뀝니다.
                  </Prose></span>
                </div>
              </>
            )}
          </section>
        )}

        {current.id === 'guide' && settings.translation_guide && (
          <GuideSetting guide={settings.translation_guide} save={save} />
        )}

        {current.id === 'dictionary' && <DictionarySetting />}

        {current.id === 'fonts' && (
          <section className="panel fonts" aria-labelledby="s-fonts">
            <div className="panel-head">
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, minWidth: 0 }}>
                <h2 id="s-fonts">글꼴</h2>
                <p className="lead"><Prose>원문 글씨의 종류에 따라 아래에서 고른 글꼴로 씁니다. 글꼴 파일(.ttf, .otf)을 글꼴 폴더에 넣으면 목록에 표시됩니다. 윈도우에 설치된 한글 글꼴도 함께 표시됩니다. 이미 번역한 책은 ‘글자만 다시 쓰기’를 해야 바뀝니다. 여러 권은 폴더의 더 보기 메뉴나 ‘책 고르기’에서 한꺼번에 할 수 있습니다.</Prose></p>
              </div>
              <button className="btn small" onClick={openFontFolder}>
                <FolderIcon />
                글꼴 폴더 열기
              </button>
            </div>
            {fonts.map((font) => (
              <Fragment key={font.style}>
              <div className="font-row">
                <label htmlFor={`font-${font.style}`}>{font.label}</label>
                <select
                  id={`font-${font.style}`}
                  name={`font-${font.style}`}
                  value={font.off ? FONT_OFF : font.lost || font.file}
                  disabled={font.off}
                  onChange={(e) => save({ fonts: { [font.style]: e.target.value } })}
                >
                  {font.off && <option value={FONT_OFF}>비활성화</option>}
                  {font.lost && lostOption(font.lost)}
                  {!settings.font_files.includes(font.file) && <option value={font.file}>{font.file || '선택 안 함'}</option>}
                  {settings.font_files.map((file) => (
                    <option key={file} value={file}>
                      {fontName(file)}
                    </option>
                  ))}
                </select>
                <FontPreview
                  file={font.off ? fontOf('standard') : font.file}
                  sample={font.sample}
                  scale={
                    font.off
                      ? widthScale(fonts.find((f) => f.style === 'standard')?.horizontal_scale)
                      : font.style === 'standard'
                        ? widthScale(font.horizontal_scale)
                        : font.horizontal_scale
                  }
                />
                {font.lost && !font.off && <LostFont>지금은 ‘{settings.font_labels?.[font.file] ?? fontName(font.file)}’ 글꼴로 씁니다.</LostFont>}
                <SourceNote style={font.style} />
                {font.can_turn_off && (
                  // 끄면 이 글씨로 판정된 글도 따로 글꼴 없이 평범한 대사처럼 쓴다 (글꼴 칸은 꺼짐)
                  <label className="check embolden">
                    <input
                      type="checkbox"
                      name={`font-off-${font.style}`}
                      checked={!!font.off}
                      onChange={(e) => save({ plain_styles: { [font.style]: e.target.checked } })}
                    />
                    {STYLE_OFF}
                  </label>
                )}
              </div>
              {font.style === 'standard' && middle && (
                // 중간 굵기 대사 — 체크하면 따로 글꼴 없이 평범한 대사 글꼴에 굵기만 더하고(글꼴 칸은 꺼짐), 풀면 글꼴을 고른다
                <div className="font-row">
                  <label htmlFor="font-middle">중간 굵기 대사</label>
                  <select
                    id="font-middle"
                    name="font-middle"
                    value={middlePlain ? FONT_OFF : middle.lost || middle.choice}
                    disabled={middlePlain}
                    onChange={(e) => {
                      setPickingMiddle(false)
                      save({ middle_font: e.target.value })
                    }}
                  >
                    {middlePlain && <option value={FONT_OFF}>비활성화</option>}
                    {middle.lost && lostOption(middle.lost)}
                    {!middlePlain && !middle.choice && !middle.lost && (
                      <option value="" disabled>
                        글꼴을 고르세요
                      </option>
                    )}
                    {middle.choice && !settings.font_files.includes(middle.choice) && <option value={middle.choice}>{middle.choice}</option>}
                    {settings.font_files.map((file) => (
                      <option key={file} value={file}>
                        {fontName(file)}
                      </option>
                    ))}
                  </select>
                  <FontPreview
                    file={middle.synthetic || !middle.file ? font.file : middle.file}
                    sample="나한테 맡겨 둬"
                    weight={middle.synthetic ? undefined : middle.weight || undefined}
                    embolden={middleEmbolden}
                    scale={widthScale(middle.synthetic ? font.horizontal_scale : middle.horizontal_scale)}
                  />
                  {middle.lost && <LostFont>지금은 평범한 대사 글꼴에 굵기를 더해 씁니다.</LostFont>}
                  <SourceNote style="middle" />
                  <label className="check embolden">
                    <input
                      type="checkbox"
                      name="middle-from-standard"
                      checked={middlePlain}
                      onChange={(e) => {
                        setPickingMiddle(!e.target.checked)
                        if (e.target.checked && (middle.choice || middle.lost)) save({ middle_font: '' })
                      }}
                    />
                    {FROM_STANDARD}
                  </label>
                </div>
              )}
              {font.style === 'standard' && (
                // 굵은 대사 — '자동'이면 평범한 대사 글꼴과 같은 가족의 굵은 파일로 저절로 정해진다
                <div className="font-row">
                  <label htmlFor="font-bold">굵은 대사</label>
                  <select
                    id="font-bold"
                    name="font-bold"
                    value={fromStandard ? FONT_OFF : bold.lost || bold.choice}
                    disabled={fromStandard}
                    onChange={(e) => save({ bold_font: e.target.value })}
                  >
                    {fromStandard && <option value={FONT_OFF}>비활성화</option>}
                    {bold.lost && lostOption(bold.lost)}
                    <option value="">
                      {bold.choice
                        ? '자동 (평범한 대사 글꼴의 굵은 글꼴)'
                        : bold.synthetic || !bold.file
                          ? `자동: ${fontName(font.file)} (합성 굵게)`
                          : `자동: ${fontName(bold.file)}${bold.emboldened ? ' + 합성 굵게' : ''}`}
                    </option>
                    {bold.choice && !settings.font_files.includes(bold.choice) && <option value={bold.choice}>{bold.choice}</option>}
                    {settings.font_files.map((file) => (
                      <option key={file} value={file}>
                        {fontName(file)}
                        {file === bold.choice && bold.emboldened ? ' + 합성 굵게' : ''}
                      </option>
                    ))}
                  </select>
                  <FontPreview
                    file={fromStandard || bold.synthetic || !bold.file ? font.file : bold.file}
                    sample="잠깐만!!"
                    weight={fromStandard ? undefined : bold.weight || 700}
                    embolden={emboldenValue}
                    scale={widthScale(fromStandard ? font.horizontal_scale : bold.horizontal_scale)}
                  />
                  {bold.lost && !fromStandard && <LostFont>지금은 ‘자동’으로 정한 글꼴로 씁니다.</LostFont>}
                  <SourceNote style="bold" />
                  {fromStandard !== undefined && (
                    <label className="check embolden">
                      <input
                        type="checkbox"
                        name="bold-from-standard"
                        checked={fromStandard}
                        onChange={(e) => save({ bold_from_standard: e.target.checked })}
                      />
                      {FROM_STANDARD}
                    </label>
                  )}
                </div>
              )}
              {font.style === 'standard' && (
                // 굵은 대사에 더하는 합성 굵기 — 0이면 더하지 않음, 1이 보통 합성 굵게. 굵은 대사 줄과 한 묶음(구분선 없음)
                <div className="font-row joined">
                  <label htmlFor="bold-embolden">굵은 대사 두께</label>
                  <div className="embolden">
                    <div className="embolden-bar">
                      <span aria-hidden="true">더하지 않음</span>
                      <input
                        id="bold-embolden"
                        name="bold-embolden"
                        type="range"
                        min={0}
                        max={embolden.max}
                        step={embolden.step}
                        value={emboldenValue}
                        aria-valuetext={emboldenText(emboldenValue, emboldenAuto)}
                        onChange={(e) => emboldenSlider.change(Number(e.target.value))}
                      />
                      <span aria-hidden="true">아주 굵게</span>
                    </div>
                    <div className="embolden-foot">
                      <span className="num" aria-hidden="true">
                        {emboldenText(emboldenValue, emboldenAuto)}
                      </span>
                      <button
                        className="btn small"
                        aria-pressed={emboldenAuto}
                        onClick={() => emboldenSlider.reset(null)}
                      >
                        자동
                      </button>
                    </div>
                    <p className="hint"><Prose>
                      {fromStandard
                        ? '평범한 대사 글꼴을 이만큼 굵게 해서 굵은 대사를 씁니다. 1이 일반적인 굵기이고 2는 그 두 배입니다. 자동은 1입니다.'
                        : '고른 굵은 대사 글꼴을 이만큼 더 굵게 합니다. 1이 일반적인 굵기이고 2는 그 두 배입니다. 자동일 때는 글꼴이 충분히 굵으면 그대로 쓰고, 아니면 1만큼 굵게 합니다.'}
                      {middle?.synthetic && ' 따로 글꼴을 사용하지 않는 중간 굵기 대사는 평범한 대사와 굵은 대사 사이 굵기가 되도록 함께 따라갑니다.'}
                    </Prose></p>
                  </div>
                </div>
              )}
              {font.style === 'standard' && width && (
                // 대사 장평 — 말풍선 안 평범한 대사·중간 굵기 대사·굵은 대사의 글자 가로 폭
                <div className="font-row">
                  <label htmlFor="dialogue-width">
                    대사 장평
                    <span className="sub">(평범·중간·굵은 대사)</span>
                  </label>
                  <div className="embolden">
                    <div className="embolden-bar">
                      <span aria-hidden="true">좁게 ({width.range[0]}%)</span>
                      <input
                        id="dialogue-width"
                        name="dialogue-width"
                        type="range"
                        min={width.range[0]}
                        max={width.range[1]}
                        step={width.step}
                        value={widthSlider.draft ?? width.value}
                        list="width-ticks"
                        aria-valuetext={`${widthSlider.draft ?? width.value}%`}
                        onChange={(e) => widthSlider.change(Number(e.target.value))}
                      />
                      <datalist id="width-ticks">
                        <option value={width.default} />
                      </datalist>
                      <span aria-hidden="true">글꼴 그대로 ({width.range[1]}%)</span>
                    </div>
                    <div className="embolden-foot">
                      <span className="num" aria-hidden="true">
                        {widthSlider.draft ?? width.value}%{(widthSlider.draft ?? width.value) === width.default ? ' (기본)' : ''}
                      </span>
                      <button
                        className="btn small"
                        aria-pressed={(widthSlider.draft ?? width.value) === width.default}
                        onClick={() => widthSlider.reset(width.default)}
                      >
                        기본값으로
                      </button>
                    </div>
                    <div className="row-sample">
                      <FontPreview file={font.file} sample={font.sample} scale={(widthSlider.draft ?? width.value) / 100} />
                    </div>
                    <p className="hint"><Prose>
                      장평은 글자의 가로 폭입니다(자간은 글자 사이 간격). 말풍선 안 평범한 대사·중간 굵기 대사·굵은 대사에 적용되며,
                      낮출수록 글자가 홀쭉해집니다.
                    </Prose></p>
                  </div>
                </div>
              )}
              </Fragment>
            ))}
          </section>
        )}

        {current.id === 'typesetting' && (
          <section className="panel" aria-labelledby="s-typesetting">
            <h2 id="s-typesetting">글자 쓰기</h2>
            <div className="setting-row">
              <div className="text">
                <b id="narration-label">해설도 평범한 대사 글꼴로 쓰기</b>
                <span><Prose>켜면 해설 글꼴로 쓰던 글자를 모두 평범한 대사 글꼴로 씁니다. 원문에서 가는 명조체로 쓴 글자, 말풍선 밖의 평범한 글자, 꼬리 없는 네모 해설 상자가 여기에 해당합니다. 이미 번역한 책은 ‘글자만 다시 쓰기’를 해야 바뀝니다.</Prose></span>
                <div className="row-sample">
                  <FontPreview file={narrationFile} sample={narrationSample} />
                </div>
              </div>
              <button className="switch" role="switch" aria-checked={settings.narration_as_standard} aria-labelledby="narration-label" onClick={() => save({ narration_as_standard: !settings.narration_as_standard })}>
                <span />
              </button>
            </div>
            <div className="divider" />
            <div className="setting-row">
              <div className="text">
                <b id="vertical-label">좁고 긴 말풍선은 세로로 쓰기</b>
                <span><Prose>세로쓰기는 항상 한 줄로만 씁니다. 끄면 모두 가로로 씁니다. 이미 번역한 책은 ‘글자만 다시 쓰기’를 해야 바뀝니다.</Prose></span>
              </div>
              <button className="switch" role="switch" aria-checked={settings.vertical_text} aria-labelledby="vertical-label" onClick={() => save({ vertical_text: !settings.vertical_text })}>
                <span />
              </button>
            </div>
            <div className="divider" />
            <div className="setting-row">
              <div className="text">
                <b id="slant-label">뾰족한 말풍선의 외침은 기울여 쓰기</b>
                <span><Prose>가시나 폭발처럼 뾰족한 말풍선에서 굵게 쓰는 느낌표 대사를 오른쪽으로 조금 기울여 씁니다. 굵은 대사와 중간 굵기 대사가 해당하고, 맞닿은 말풍선의 굵은 대사도 함께 기울입니다. 평범한 대사처럼 가는 글씨, 둥근 말풍선, 세로로 쓴 대사는 기울이지 않습니다. 정식 발매본도 출판사마다 달라서 기본값은 꺼짐입니다. 이미 번역한 책은 ‘글자만 다시 쓰기’를 해야 바뀝니다.</Prose></span>
                <div className="row-sample">
                  <FontPreview
                    file={fromStandard || bold.synthetic || !bold.file ? fontOf('standard') : bold.file}
                    sample="거기 서!!"
                    weight={fromStandard ? undefined : bold.weight || 700}
                    embolden={emboldenValue}
                    scale={widthScale(fromStandard ? fonts.find((f) => f.style === 'standard')?.horizontal_scale : bold.horizontal_scale)}
                    slant={settings.slant_exclamations}
                  />
                </div>
              </div>
              <button className="switch" role="switch" aria-checked={settings.slant_exclamations} aria-labelledby="slant-label" onClick={() => save({ slant_exclamations: !settings.slant_exclamations })}>
                <span />
              </button>
            </div>
            {settings.pair_size_mode && (
              <>
                <div className="divider" />
                <div className="setting-row fit">
                  <div className="text">
                    <b id="pair-size-label">맞닿은 말풍선 크기 맞추기</b>
                    <span><Prose>서로 붙은 말풍선의 원문 크기가 다르게 판정되었을 때 크기를 맞추는 방식입니다. ‘작은 쪽에 맞춤’은 원문 여백을 살려 작은 쪽에 맞추고, ‘큰 쪽에 맞춤’은 큰 쪽에 맞춰 글자가 커집니다. ‘보정 안 함’은 말풍선마다 각자 원래 크기로 씁니다. 이미 번역한 책은 ‘글자만 다시 쓰기’를 해야 바뀝니다.</Prose></span>
                    <div className="fit-mode">
                      <label htmlFor="pair-size-mode">맞추기 방식</label>
                      <select
                        id="pair-size-mode"
                        name="pair-size-mode"
                        className="select"
                        aria-labelledby="pair-size-label"
                        value={settings.pair_size_mode.value}
                        onChange={(e) => save({ pair_size_mode: e.target.value })}
                      >
                        {settings.pair_size_mode.choices.map((c) => (
                          <option key={c.id} value={c.id}>{c.label}</option>
                        ))}
                      </select>
                    </div>
                    <PairSizePreview file={fontOf('standard')} mode={settings.pair_size_mode.value} />
                  </div>
                </div>
              </>
            )}
            {settings.freeform_rim && (
              <>
                <div className="divider" />
                <RimSetting rim={settings.freeform_rim} save={save} file={narrationFile} />
              </>
            )}
            {settings.freeform_fit_mode && settings.freeform_shrink_min && settings.freeform_widen_max && (
              <>
                <div className="divider" />
                <FreeformFitSetting
                  mode={settings.freeform_fit_mode}
                  shrink={settings.freeform_shrink_min}
                  widen={settings.freeform_widen_max}
                  save={save}
                />
              </>
            )}
          </section>
        )}

        {current.id === 'computer' && (
          <section className="panel" aria-labelledby="s-computer">
            <h2 id="s-computer">컴퓨터</h2>
            {system && !system.gpu && (
              <div className="notice warning" role="status">
                <AlertIcon />
                <span className="grow"><Prose>
                  NVIDIA 그래픽카드를 찾지 못해 번역이 매우 느립니다. 그래픽카드가 있으면 NVIDIA 드라이버를 최신 버전으로 설치한 뒤 딸깍을 다시 켜세요.
                </Prose></span>
              </div>
            )}
            {settings.batch_scale && (
              <div className="choice">
                <label htmlFor="batch-scale">배치 크기</label>
                <select
                  id="batch-scale"
                  name="batch-scale"
                  className="select"
                  style={{ alignSelf: 'flex-start', minWidth: 180 }}
                  value={settings.batch_scale.value}
                  onChange={(e) => save({ batch_scale: Number(e.target.value) })}
                >
                  {settings.batch_scale.choices.map((choice) => (
                    <option key={choice.id} value={choice.id}>
                      {choice.label}
                    </option>
                  ))}
                </select>
                <span className="help"><Prose>
                  글자를 읽고 지울 때 한 번에 처리하는 양입니다. 그래픽카드 메모리(VRAM)가 8GB 이상이면 ‘기본’을, 6GB면 ‘기본의 1/4’을
                  권장합니다. ‘기본의 1/4’은 글자를 다시 읽을 때만 해당 모델을 그래픽카드에 올려 메모리를 아낍니다.
                </Prose></span>
                <span className="help"><Prose>
                  RTX 5070 Ti(16GB)에서 메모리 사용량을 제한해 확인했습니다. 실제 카드와 원고에 따라 필요한 메모리는 달라질 수 있습니다.
                  {system?.gpu ? ` 지금 그래픽카드: ${system.gpu}` : ''}
                </Prose></span>
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  )
}
