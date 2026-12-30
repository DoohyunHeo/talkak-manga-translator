import { isPageMode, type Job } from './api'
import { formatDuration } from './hooks'

/** 멈추기를 누른 뒤 무엇을 마치고 멈추는지 — 단계마다 다르다. */
export function stoppingLine(job: Job): string {
  if (job.stage === 'typesetting')
    return translationLeft(job) // 번역을 받은 쪽부터 쓰는 동안에는 남은 번역도 돈다
      ? '쓰던 쪽과 이미 요청한 번역까지 마친 뒤 멈춥니다. 끝낸 쪽은 저장됩니다.'
      : '쓰던 쪽까지 마친 뒤 멈춥니다. 끝낸 쪽은 저장됩니다.'
  if (job.mode === 'rebreak') return '이미 보낸 요청의 응답까지 받은 뒤 멈춥니다. 받은 응답은 저장됩니다.'
  if (isPageMode(job.mode)) return '이미 보낸 요청의 응답까지 받은 뒤 멈춥니다. 전의 번역은 그대로 남습니다.'
  if (job.stage === 'reading' || job.stage === 'translating')
    return '읽던 묶음과 이미 요청한 번역까지 마친 뒤 멈춥니다. 읽은 쪽은 저장되므로 이어서 번역할 때 다시 읽지 않습니다.'
  return '곧 멈춥니다.'
}

/** 뒤에서 도는 번역 가운데 아직 안 받은 묶음 수 (번역 정보가 없으면 null). */
export function translationLeft(job: Job): number | null {
  return job.translation && job.translation.total ? job.translation.total - job.translation.done : null
}

/** 지금 작업이 어디까지 왔는지 한 문장으로 — 끝났을 때 읽어 주는 알림과 작업 표시의 풀이. waiting은 기다리는 책의 권 수. */
export function jobLine(job: Job, waiting = 0): string {
  const line = jobStateLine(job)
  return waiting && job.status === 'running' && !job.stopping ? `${line} · ${waiting}권 대기 중` : line
}

function jobStateLine(job: Job): string {
  if (job.status === 'running') {
    if (job.stopping) return '멈추는 중입니다'
    switch (job.stage) {
      case 'preparing':
        return job.download ? `모델 파일을 받는 중입니다 (${job.download.index}/${job.download.count})` : '준비하는 중입니다'
      case 'reading':
        return `읽는 중입니다${job.batches > 1 ? ` (묶음 ${job.batch}/${job.batches})` : ''}`
      case 'translating': {
        const left = translationLeft(job)
        if (job.mode === 'rebreak')
          return left ? `줄바꿈 위치를 물어보는 중입니다 (남은 ${left}묶음)` : '줄바꿈 위치를 물어보는 중입니다'
        return left
          ? `번역을 기다리는 중입니다 (남은 ${left}묶음)`
          : `번역을 기다리는 중입니다 (${formatDuration(job.stage_elapsed_sec)}째)`
      }
      case 'typesetting': {
        const eta = job.eta_sec !== null ? `, 약 ${formatDuration(job.eta_sec)} 남음` : ''
        const count = job.pages_total ? ` (${job.pages_done} / ${job.pages_total}쪽${eta})` : ''
        return `${job.mode === 'retypeset' || job.mode === 'rebreak' ? '다시 쓰는' : '지우고 쓰는'} 중입니다${count}`
      }
    }
  }
  if (job.status === 'done') {
    if (isPageMode(job.mode)) return `고른 ${job.pages.length}쪽을 다시 번역했습니다`
    if (job.pages.length) return `고친 ${job.pages.length}쪽을 다시 썼습니다`
    if (job.mode === 'rebreak') return '줄바꿈을 다듬어 다시 썼습니다'
    return job.mode === 'retypeset' ? '글자를 다시 썼습니다' : '번역을 모두 끝냈습니다'
  }
  if (job.status === 'stopped' && isPageMode(job.mode)) return '쪽을 다시 번역하다가 멈췄습니다'
  if (job.status === 'stopped')
    return job.mode === 'rebreak'
      ? '멈췄습니다. 책 화면의 메뉴에서 줄바꿈 다듬기를 다시 할 수 있습니다'
      : '멈췄습니다. 책 화면에서 이어서 번역할 수 있습니다'
  if (job.status === 'incomplete') return '끝나지 않은 쪽이 남았습니다. 책 화면에서 확인하세요'
  return '작업이 멈췄습니다. 책 화면에서 이유를 확인하세요'
}

/** 먹 기둥의 작업 표시에 쓰는 짧은 말. */
export function jobShort(job: Job): string {
  if (job.status === 'running') {
    if (job.stopping) return '멈추는 중'
    switch (job.stage) {
      case 'preparing':
        return job.download ? `모델 파일 받는 중 ${job.download.index}/${job.download.count}` : '준비하는 중'
      case 'reading':
        return '읽는 중'
      case 'translating':
        return job.mode === 'rebreak' ? '줄바꿈 위치 묻는 중' : '번역 기다리는 중'
      case 'typesetting': {
        const count = job.pages_total ? `${job.pages_done} / ${job.pages_total}쪽` : '쓰는 중'
        return job.eta_sec !== null ? `${count} · 약 ${formatDuration(job.eta_sec)}` : count
      }
    }
  }
  if (job.status === 'done')
    return isPageMode(job.mode) ? `${job.pages.length}쪽을 다시 번역함` : job.pages.length ? `고친 ${job.pages.length}쪽을 다시 씀` : '완료했습니다'
  if (job.status === 'incomplete') return '남은 쪽이 있습니다'
  return job.status === 'stopped' ? '멈췄습니다' : '멈췄습니다 — 이유 보기'
}

/** 쓰기 단계의 진행률 (그 밖의 때는 null). */
export function typesetPercent(job: Job): number | null {
  return job.status === 'running' && job.stage === 'typesetting' && job.pages_total
    ? Math.round((job.pages_done / job.pages_total) * 100)
    : null
}
