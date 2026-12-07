/// <reference types="vite/client" />

import type {
  InspectResponse,
  PathChoice,
  PreviewResponse,
  TrainOptions,
  TrainResponse
} from '../../shared/types'

export {}

declare global {
  interface Window {
    tinytrain: {
      handshake: () => Promise<unknown>
      getStatus: () => Promise<unknown>
      train: (options: TrainOptions) => Promise<TrainResponse>
      cancel: () => Promise<unknown>
      chooseCsv: () => Promise<PathChoice>
      inspectDataset: (options: { path: string; target?: string }) => Promise<InspectResponse>
      previewDataset: (options: { path: string; limit?: number }) => Promise<PreviewResponse>
      sampleDatasetPath: () => Promise<string>
      chooseDirectory: () => Promise<PathChoice>
      openPath: (path: string) => Promise<string>
      showItemInFolder: (path: string) => Promise<void>
      onEvent: (callback: (event: unknown) => void) => () => void
      onStatus: (callback: (status: unknown) => void) => () => void
      onFileDropped: (callback: (path: string) => void) => () => void
    }
  }
}
