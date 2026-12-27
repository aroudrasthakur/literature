/** Splits depend only on the deal group and a fixed salt. */
import { sha256Hex } from './canonical.ts'

/**
 * Identifies a deal up to seat rotation, so a rotated copy is recognised.
 * `owners` gives the seat index of each card in catalog order.
 */
export function dealFingerprint(owners: readonly number[]): string {
  const rotations = [0, 1, 2, 3, 4, 5].map((turn) =>
    owners.map((owner) => (owner + turn) % 6).join(''),
  )
  return sha256Hex(rotations.sort()[0])
}

export type Split = 'train' | 'validation' | 'test'

const PARTS = 10_000

export function splitOf(dealGroupId: string, salt: string): Split {
  const digest = sha256Hex(`literature-split/1|${salt}|${dealGroupId}`)
  // 48 bits over 10,000 parts: the remainder's bias is below 1 in 10^10.
  const part = parseInt(digest.slice(0, 12), 16) % PARTS
  if (part < 8_000) return 'train'
  return part < 9_000 ? 'validation' : 'test'
}
