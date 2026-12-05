import { contextBridge, ipcRenderer } from 'electron'

const api = {
  handshake: (): Promise<unknown> => ipcRenderer.invoke('engine:handshake'),
  trainDemo: (): Promise<unknown> => ipcRenderer.invoke('engine:trainDemo'),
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
