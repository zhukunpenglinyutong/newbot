// @vitest-environment node
import { afterEach, beforeEach, expect, it } from 'vitest'
import { setLanguage } from '../shared/language'
import { saveFlows } from './flows'
import { createStore, type Store } from './store'

let store: Store
beforeEach(() => {
  store = createStore(':memory:')
  store.syncRoster([{ id: 'chief', name: '主管' }])
})
afterEach(() => {
  setLanguage('zh')
  store.close()
})

const flow = (id: string, chars: number) => ({
  id,
  name: '查',
  when: '早',
  steps: ['查'.repeat(chars - 3)],
  notes: ['报'],
  updatedAt: 1,
})

it.each([
  ['zh', /现有流程共 19,900 字.*20,040 字.*20,000 字.*精简 40 字/u],
  ['en', /19,900.*20,040.*20,000.*40/u],
] as const)(
  'distinguishes the saved total from an oversized proposal and reports the shortfall in %s',
  (language, reason) => {
    setLanguage(language)
    const before = [flow('first', 19_900)]
    store.updateBot('chief', { flows: before })
    expect(() => saveFlows(store, 'chief', (flows) => [...flows, flow('new', 140)])).toThrow(reason)
    expect(store.readBotFlows('chief')).toEqual(before)
  },
)

it('allows an edit that fills the remaining space exactly', () => {
  store.updateBot('chief', { flows: [flow('first', 19_900)] })
  const full = flow('first', 20_000)
  saveFlows(store, 'chief', () => [full])
  expect(store.readBotFlows('chief')).toEqual([full])
})

it('allows a user to shorten older flows that still exceed the current limit', () => {
  store.updateBot('chief', { flows: [flow('first', 21_000)] })
  const shorter = flow('first', 20_100)
  saveFlows(store, 'chief', () => [shorter])
  expect(store.readBotFlows('chief')).toEqual([shorter])
})
