/// <reference types="vite/client" />

import type { DirectoryChoice, TrainOptions, TrainResponse } from '../../shared/types'

export {}

declare global {
  interface Window {
    tinytrain: {
      handshake: () => Promise<unknown>
      train: (options: TrainOptions) => Promise<TrainResponse>
      cancel: () => Promise<unknown>
      chooseDirectory: () => Promise<DirectoryChoice>
      openPath: (path: string) => Promise<string>
      showItemInFolder: (path: string) => Promise<void>
      onEvent: (callback: (event: unknown) => void) => () => void
      onStatus: (callback: (status: unknown) => void) => () => void
    }
  }
}
