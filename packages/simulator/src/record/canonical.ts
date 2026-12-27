/** Stable serialization: sorted keys, no lossy values. */
import { createHash } from 'node:crypto'

export function canonicalJson(value: unknown): string {
  if (value === null || typeof value === 'boolean') return String(value)
  if (typeof value === 'string') return JSON.stringify(value)
  if (typeof value === 'number' && Number.isFinite(value)) {
    return JSON.stringify(value)
  }
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(',')}]`
  }
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>
    const fields = Object.keys(record)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`)
    return `{${fields.join(',')}}`
  }
  // undefined, functions, symbols, bigint, NaN and Infinity are bugs here.
  throw new TypeError(`Value cannot be serialized: ${typeof value}`)
}

export function sha256Hex(text: string): string {
  return createHash('sha256').update(text).digest('hex')
}
