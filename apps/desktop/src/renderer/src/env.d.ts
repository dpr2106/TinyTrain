/// <reference types="vite/client" />

import type {
  BundleManifestResponse,
  EngineRestartResponse,
  HistoryDeleteOptions,
  HistoryDeleteResponse,
  HistoryExportOptions,
  HistoryExportResponse,
  HistoryListOptions,
  HistoryListResponse,
  InspectResponse,
  PathChoice,
  PredictOptions,
  PredictResponse,
  PreviewResponse,
  SaveDialogOptions,
  SaveTextOptions,
  SaveTextResponse,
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
      predict: (options: PredictOptions) => Promise<PredictResponse>
      cancel: () => Promise<unknown>
      restartEngine: () => Promise<EngineRestartResponse>
      readBundleManifest: (path: string) => Promise<BundleManifestResponse>
      copyText: (text: string) => Promise<void>
      listHistory: (options?: HistoryListOptions) => Promise<HistoryListResponse>
      deleteHistory: (options: HistoryDeleteOptions) => Promise<HistoryDeleteResponse>
      exportHistory: (options: HistoryExportOptions) => Promise<HistoryExportResponse>
      chooseCsv: () => Promise<PathChoice>
      inspectDataset: (options: { path: string; target?: string }) => Promise<InspectResponse>
      previewDataset: (options: { path: string; limit?: number }) => Promise<PreviewResponse>
      sampleDatasetPath: () => Promise<string>
      chooseDirectory: () => Promise<PathChoice>
      chooseBundle: () => Promise<PathChoice>
      chooseSave: (options?: SaveDialogOptions) => Promise<PathChoice>
      saveText: (options: SaveTextOptions) => Promise<SaveTextResponse>
      openPath: (path: string) => Promise<string>
      showItemInFolder: (path: string) => Promise<void>
      onEvent: (callback: (event: unknown) => void) => () => void
      onStatus: (callback: (status: unknown) => void) => () => void
      onFileDropped: (callback: (path: string) => void) => () => void
    }
  }
}
