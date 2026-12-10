import { afterEach, describe, expect, it, vi } from 'vitest'

import { readStorage, removeStorage, writeStorage } from './storage'

describe('storage helpers', () => {
  afterEach(() => {
    window.localStorage.clear()
    vi.restoreAllMocks()
  })

  it('returns the fallback when a key is missing', () => {
    expect(readStorage('missing', { value: 1 })).toEqual({ value: 1 })
  })

  it('round-trips JSON values', () => {
    writeStorage('round-trip', { a: 1, b: ['x'] })
    expect(readStorage('round-trip', null)).toEqual({ a: 1, b: ['x'] })
  })

  it('returns the fallback when stored data is corrupt', () => {
    window.localStorage.setItem('broken', '{not-json')
    expect(readStorage('broken', 'fallback')).toBe('fallback')
  })

  it('removes keys', () => {
    writeStorage('temporary', true)
    removeStorage('temporary')
    expect(window.localStorage.getItem('temporary')).toBeNull()
  })

  it('swallows write failures', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('quota')
    })
    expect(() => writeStorage('key', 'value')).not.toThrow()
  })
})
