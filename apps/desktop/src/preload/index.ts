import { contextBridge, ipcRenderer, webUtils } from 'electron'

import type {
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
  TrainOptions,
  TrainResponse
} from '../shared/types'

const api = {
  handshake: (): Promise<unknown> => ipcRenderer.invoke('engine:handshake'),
  getStatus: (): Promise<unknown> => ipcRenderer.invoke('engine:status'),
  train: (options: TrainOptions): Promise<TrainResponse> =>
    ipcRenderer.invoke('engine:train', options),
  predict: (options: PredictOptions): Promise<PredictResponse> =>
    ipcRenderer.invoke('engine:predict', options),
  cancel: (): Promise<unknown> => ipcRenderer.invoke('engine:cancel'),
  listHistory: (options?: HistoryListOptions): Promise<HistoryListResponse> =>
    ipcRenderer.invoke('history:list', options),
  deleteHistory: (options: HistoryDeleteOptions): Promise<HistoryDeleteResponse> =>
    ipcRenderer.invoke('history:delete', options),
  exportHistory: (options: HistoryExportOptions): Promise<HistoryExportResponse> =>
    ipcRenderer.invoke('history:export', options),
  chooseCsv: (): Promise<PathChoice> => ipcRenderer.invoke('dataset:chooseFile'),
  inspectDataset: (options: { path: string; target?: string }): Promise<InspectResponse> =>
    ipcRenderer.invoke('dataset:inspect', options),
  previewDataset: (options: { path: string; limit?: number }): Promise<PreviewResponse> =>
    ipcRenderer.invoke('dataset:preview', options),
  sampleDatasetPath: (): Promise<string> => ipcRenderer.invoke('dataset:samplePath'),
  chooseDirectory: (): Promise<PathChoice> =>
    ipcRenderer.invoke('dialog:chooseDirectory'),
  chooseBundle: (): Promise<PathChoice> => ipcRenderer.invoke('dialog:chooseBundle'),
  chooseSave: (options?: SaveDialogOptions): Promise<PathChoice> =>
    ipcRenderer.invoke('dialog:chooseSave', options),
  openPath: (path: string): Promise<string> => ipcRenderer.invoke('shell:openPath', path),
  showItemInFolder: (path: string): Promise<void> =>
    ipcRenderer.invoke('shell:showItemInFolder', path),
  onEvent: (callback: (event: unknown) => void): (() => void) => {
    const listener = (_event: Electron.IpcRendererEvent, payload: unknown): void =>
      callback(payload)
    ipcRenderer.on('engine:event', listener)
    return () => ipcRenderer.removeListener('engine:event', listener)
  },
  onStatus: (callback: (status: unknown) => void): (() => void) => {
    const listener = (_event: Electron.IpcRendererEvent, payload: unknown): void =>
      callback(payload)
    ipcRenderer.on('engine:status', listener)
    return () => ipcRenderer.removeListener('engine:status', listener)
  },
  onFileDropped: (callback: (path: string) => void): (() => void) => {
    const onDrop = (event: DragEvent): void => {
      const file = event.dataTransfer?.files?.[0]
      if (!file) {
        return
      }
      const path = webUtils.getPathForFile(file)
      if (path) {
        callback(path)
      }
    }
    window.addEventListener('drop', onDrop)
    return () => window.removeEventListener('drop', onDrop)
  }
}

contextBridge.exposeInMainWorld('tinytrain', api)

export type TinyTrainApi = typeof api
