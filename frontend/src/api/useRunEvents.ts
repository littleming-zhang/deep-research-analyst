import { useEffect } from 'react'
import type { RunEvent } from './contracts'

export function useRunEvents(runId: string | null, onEvent: (event: RunEvent) => void) {
  useEffect(() => {
    if (!runId) return
    const source = new EventSource(`/api/runs/${runId}/events`)
    source.onmessage = (message) => {
      try {
        const event = JSON.parse(message.data) as RunEvent
        onEvent(event)
        if (
          event.event === 'run.completed' ||
          event.event === 'run.failed' ||
          event.event === 'run.cancelled'
        )
          source.close()
      } catch {
        /* Ignore malformed network frames. */
      }
    }
    return () => source.close()
  }, [runId, onEvent])
}
