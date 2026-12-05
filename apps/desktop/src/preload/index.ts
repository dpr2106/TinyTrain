import { contextBridge, ipcRenderer } from 'electron'

import type { DirectoryChoice, TrainOptions, TrainResponse } from '../shared/types'

const api = {
  handshake: (): Promise<unknown> => ipcRenderer.invoke('engine:handshake'),
  train: (options: TrainOptions): Promise<TrainResponse> =>
    ipcRenderer.invoke('engine:train', options),
  cancel: (): Promise<unknown> => ipcRenderer.invoke('engine:cancel'),
  chooseDirectory: (): Promise<DirectoryChoice> =>
    ipcRenderer.invoke('dialog:chooseDirectory'),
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
  }
}

contextBridge.exposeInMainWorld('tinytrain', api)

export type TinyTrainApi = typeof api
