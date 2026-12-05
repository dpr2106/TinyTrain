/// <reference types="vite/client" />

import type {
  InspectResponse,
  PathChoice,
  TrainOptions,
  TrainResponse
} from '../../shared/types'

export {}

declare global {
  interface Window {
    tinytrain: {
      handshake: () => Promise<unknown>
      train: (options: TrainOptions) => Promise<TrainResponse>
      cancel: () => Promise<unknown>
      chooseCsv: () => Promise<PathChoice>
      inspectDataset: (options: { path: string; target?: string }) => Promise<InspectResponse>
      sampleDatasetPath: () => Promise<string>
      chooseDirectory: () => Promise<PathChoice>
      openPath: (path: string) => Promise<string>
      showItemInFolder: (path: string) => Promise<void>
      onEvent: (callback: (event: unknown) => void) => () => void
      onStatus: (callback: (status: unknown) => void) => () => void
    }
  }
}
