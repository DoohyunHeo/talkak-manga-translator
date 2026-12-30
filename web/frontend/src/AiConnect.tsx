import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { api, post, type Ai, type AiStatus } from './api'
import { useApp } from './App'
import { AlertIcon, CheckIcon, CopyIcon } from './icons'
import { Prose } from './Prose'

const POLL_MS = 1500

export type AiConnection = {
  status: AiStatus | null
  checking: boolean
  error: string // 연결 상태를 받지 못한 까닭
  /** anew면 번역하다가 로그인을 거절당한 AI도 다시 믿어 본다 */
  check: (anew?: boolean) => Promise<void>
  connect: (id: string) => Promise<void>
  cancel: () => Promise<void>
}

/** 번역 AI마다의 연결 상태 — 화면을 열 때 로그인 상태를 한 번 확인하고, 연결하는 동안에는 끝날 때까지 지켜본다.
 *  onConnected는 지켜보던 연결이 끝나 쓸 수 있게 된 AI를, onChecked는 로그인 확인이 끝난 것을 알린다. */
export function useAiConnection(onConnected: (ai: Ai) => void, onChecked?: () => void): AiConnection {
  const { toast } = useApp()
  const [status, setStatus] = useState<AiStatus | null>(null)
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState('')
  const shown = useRef(false)
  const order = useRef(0) // 늦게 온 옛 상태가 새 상태를 덮지 않게
  const handlers = useRef({ onConnected, onChecked })
  handlers.current = { onConnected, onChecked }

  const read = useCallback(async (request: () => Promise<AiStatus>) => {
    const mine = ++order.current
    const value = await request()
    if (!shown.current || mine !== order.current) return null
    setStatus(value)
    setError('')
    return value
  }, [])

  const check = useCallback(async (anew = false) => {
    setChecking(true)
    try {
      await read(() => api<AiStatus>('/api/ai')) // 설치 여부부터 바로 보인다
      await post('/api/ai/check', { anew })
      await read(() => api<AiStatus>('/api/ai'))
      if (shown.current) handlers.current.onChecked?.()
    } catch (e) {
      if (shown.current) setError((e as Error).message)
    } finally {
      if (shown.current) setChecking(false)
    }
  }, [read])

  useEffect(() => {
    shown.current = true
    check()
    return () => {
      shown.current = false
    }
  }, [check])

  const watching = status?.connecting?.id
  useEffect(() => {
    if (!watching) return
    let timer = 0
    let stopped = false
    const look = async () => {
      const value = await read(() => api<AiStatus>('/api/ai')).catch(() => null) // 연결이 끊긴 것은 화면 위 띠가 알린다
      if (stopped && !value) return
      if (value && !value.connecting) {
        const ai = value.backends.find((b) => b.id === watching)
        if (ai?.login) handlers.current.onConnected(ai)
        return
      }
      if (!stopped) timer = window.setTimeout(look, POLL_MS)
    }
    timer = window.setTimeout(look, POLL_MS)
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [watching, read])

  const ask = async (request: () => Promise<AiStatus>) => {
    try {
      await read(request)
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }
  return {
    status,
    checking,
    error,
    check,
    connect: (id) => ask(() => post<AiStatus>(`/api/ai/${id}/connect`)),
    cancel: () => ask(() => api<AiStatus>('/api/ai/connect', { method: 'DELETE' })),
  }
}

/** 번역 AI 하나 — 이름, 지금 상태, 할 일 단추. children은 연결하는 중이 아닐 때 덧붙이는 단추. */
export function AiRow({ ai, connection, children }: { ai: Ai; connection: AiConnection; children?: ReactNode }) {
  const { status, checking } = connection
  const stage = status?.connecting?.id === ai.id ? status.connecting.stage : null
  const failure = !stage && !ai.login && status?.failure?.id === ai.id ? status.failure.message : ''
  // 누른 단추가 다른 단추로 바뀌면 키보드 초점을 바뀐 단추로 옮긴다
  const actions = useRef<HTMLDivElement>(null)
  const lastStage = useRef(stage)
  useEffect(() => {
    const changed = !lastStage.current !== !stage
    lastStage.current = stage
    if (changed && document.activeElement === document.body) actions.current?.querySelector('button')?.focus()
  }, [stage])
  const text =
    stage === 'install'
      ? `${ai.label}를 설치하는 중입니다. 인터넷 속도에 따라 몇 분 걸릴 수 있습니다.`
      : stage === 'login'
        ? `새로 열린 로그인 창에서 ${ai.account} 계정으로 로그인하세요. 끝나면 자동으로 연결됩니다. 창이 보이지 않으면 작업 표시줄을 확인하세요.${status?.connecting?.again ? ' 로그인을 마쳤는데 창이 그대로 있으면 창을 닫으세요.' : ''}`
        : ai.login
          ? '연결됐습니다.'
          : !ai.found
            ? `${ai.account} 계정이 있으면 설치해서 쓸 수 있습니다.`
            : ai.login === false
              ? `로그인이 필요합니다. ${ai.account} 계정으로 로그인하세요.`
              : checking
                ? '로그인 상태를 확인하는 중…'
                : '로그인 상태를 확인하지 못했습니다. 인터넷 연결을 확인하세요.'
  const tone = ai.login ? 'ok' : ai.found && !checking ? 'bad' : ''
  return (
    <div className="setting-row ai-row">
      <div className="text">
        <b>
          {ai.service} <small translate="no">{ai.label}</small>
        </b>
        <span role="status" className={`ai-state ${stage ? '' : tone}`}>
          {stage || (ai.found && ai.login === null && checking) ? (
            <span className="spinner" aria-hidden="true" />
          ) : tone === 'ok' ? (
            <CheckIcon />
          ) : tone === 'bad' ? (
            <AlertIcon />
          ) : null}
          <span>
            <Prose>{text}</Prose>
          </span>
        </span>
        {failure && (
          <span className="error-text" role="alert">
            <Prose>{failure}</Prose>
          </span>
        )}
      </div>
      <div className="ai-actions" ref={actions}>
        {stage ? (
          <button className="btn small" onClick={connection.cancel} aria-label={`${ai.service} 연결 취소`}>
            취소
          </button>
        ) : (
          <>
            {!ai.login && !(ai.found && ai.login === null && checking) && (
              <button
                className="btn small"
                onClick={() => connection.connect(ai.id)}
                disabled={!!status?.connecting}
                aria-label={`${ai.service} ${ai.found ? '로그인' : '설치하고 로그인'}`}
              >
                {ai.found ? '로그인' : '설치하고 로그인'}
              </button>
            )}
            {children}
          </>
        )}
      </div>
    </div>
  )
}

/** 설치와 로그인 상태를 다시 확인하는 단추. */
export function CheckButton({ connection }: { connection: AiConnection }) {
  const { status, checking, check } = connection
  const busy = checking || !!status?.connecting
  return (
    <button className="btn small" onClick={() => !busy && check(true)} aria-disabled={busy}>
      {checking && <span className="spinner" aria-hidden="true" />}
      연결 확인
    </button>
  )
}

/** 연결 상태를 받지 못했을 때의 알림. */
export function ConnectionError({ connection }: { connection: AiConnection }) {
  const { error, checking, check } = connection
  if (!error) return null
  return (
    <div className="notice error" role="alert">
      <AlertIcon />
      <span className="grow">연결 상태를 불러오지 못했습니다. {error}</span>
      <button className="btn small" onClick={() => check()} disabled={checking}>
        다시 시도
      </button>
    </div>
  )
}

/** 단추로 되지 않을 때 직접 연결하는 명령 — 단추가 하는 일과 같다. */
export function ManualConnect({ list, children }: { list: Ai[]; children?: ReactNode }) {
  const { toast } = useApp()
  const [copied, setCopied] = useState('')
  const copy = async (ai: Ai) => {
    try {
      await navigator.clipboard.writeText(ai.command)
      setCopied(ai.id)
      window.setTimeout(() => setCopied(''), 2000)
    } catch {
      toast('복사하지 못했습니다. 명령을 직접 선택해서 복사하세요.', 'error')
    }
  }
  return (
    <details className="manual">
      <summary>버튼으로 연결되지 않으면</summary>
      <div className="manual-body">
        <p>
          <Prose>PowerShell을 열고 아래 명령을 붙여 넣으면 설치와 로그인을 똑같이 합니다. 끝나면 ‘연결 확인’을 누르세요.</Prose>
        </p>
        {list.map((ai) => (
          <div key={ai.id} className="manual-command">
            <b id={`command-${ai.id}`}>{ai.service}</b>
            <code className="cmd" tabIndex={0} aria-labelledby={`command-${ai.id}`} translate="no">
              {ai.command}
            </code>
            <button className="btn small" onClick={() => copy(ai)} aria-label={`${ai.service} 연결 명령 복사`}>
              <CopyIcon />
              {copied === ai.id ? '복사됨' : '복사'}
            </button>
          </div>
        ))}
        {children}
      </div>
    </details>
  )
}
