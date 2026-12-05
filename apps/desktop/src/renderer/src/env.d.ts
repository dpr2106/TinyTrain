/// <reference types="vite/client" />

export {}

declare global {
  interface Window {
    tinytrain: {
      handshake: () => Promise<unknown>
      trainDemo: () => Promise<unknown>
      onEvent: (callback: (event: unknown) => void) => () => void
      onStatus: (callback: (status: unknown) => void) => () => void
    }
  }
}
