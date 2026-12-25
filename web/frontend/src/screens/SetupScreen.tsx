import { useState, type FormEvent } from 'react'
import { AiRow, CheckButton, ConnectionError, ManualConnect, useAiConnection } from '../AiConnect'
import { Prose } from '../Prose'
import { put, type Ai } from '../api'
import { useApp } from '../App'
import { useDocumentTitle } from '../hooks'

/** 첫 실행 — 번역을 맡을 AI(Claude·ChatGPT·Gemini)가 하나도 설치돼 있지 않을 때. */
export function SetupScreen({ onSkip }: { onSkip: () => void }) {
  const { refreshSystem, toast } = useApp()
  const [path, setPath] = useState('')
  const [pathError, setPathError] = useState('')
  useDocumentTitle('번역 AI 연결')

  // 고른 AI로 번역하게 정하고 다음 화면으로 넘어간다
  const use = async (ai: Ai) => {
    try {
      await put('/api/settings', { translation_backend: ai.id })
      toast(`연결했습니다. ${ai.service}로 번역합니다.`)
      await refreshSystem()
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }
  const connection = useAiConnection(use)
  const { status, error, check } = connection

  const savePath = async (event: FormEvent) => {
    event.preventDefault()
    if (!path.trim()) {
      setPathError('agy.exe 위치를 입력하세요.')
      return
    }
    try {
      await put('/api/settings', { agy_path: path.trim() })
      await check()
    } catch (e) {
      setPathError((e as Error).message)
    }
  }

  return (
    <div className="welcome" style={{ gap: 24 }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h1>번역에 쓸 AI를 연결하세요</h1>
        <p><Prose>
          구독하고 있는 AI를 하나 고르세요. 필요한 프로그램을 설치하고 로그인 창을 열어 드립니다. 로그인은 한 번만 하면 되고,
          API 키는 필요 없습니다.
        </Prose></p>
      </div>
      <ConnectionError connection={connection} />
      <section className="panel" aria-label="번역 AI">
        {!status && !error && <p role="status">불러오는 중…</p>}
        {status?.backends.map((ai) => (
          <AiRow key={ai.id} ai={ai} connection={connection}>
            {ai.login && (
              <button className="btn small primary" onClick={() => use(ai)} aria-label={`${ai.service}로 번역하기`}>
                이 AI로 번역하기
              </button>
            )}
          </AiRow>
        ))}
        {status && (
          <div className="setting-row ai-foot">
            <div className="text">
              <span><Prose>설치할 때 200~400MB를 내려받습니다. 직접 설치하거나 로그인했다면 ‘연결 확인’을 누르세요.</Prose></span>
            </div>
            <CheckButton connection={connection} />
          </div>
        )}
      </section>
      {status && (
        <ManualConnect list={status.backends}>
          <form className="field" onSubmit={savePath}>
            <label htmlFor="setup-path">Antigravity CLI를 다른 곳에 설치했다면 agy.exe 위치를 입력하세요</label>
            <div className="row">
              <input id="setup-path" name="setup-path" className="input" value={path} onChange={(e) => { setPath(e.target.value); setPathError('') }} placeholder="C:\Users\…\AppData\Local\agy\bin\agy.exe" spellCheck={false} autoComplete="off" />
              <button className="btn" type="submit">저장</button>
            </div>
            {pathError && <span className="error-text" role="alert">{pathError}</span>}
          </form>
        </ManualConnect>
      )}
      <div>
        <button className="link" onClick={onSkip}>
          나중에 하기 (이미 번역한 책은 볼 수 있습니다)
        </button>
      </div>
    </div>
  )
}
