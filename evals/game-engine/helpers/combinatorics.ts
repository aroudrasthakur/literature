export function cartesian<T>(lists: readonly (readonly T[])[]): T[][] {
  return lists.reduce<T[][]>(
    (acc, list) =>
      acc.flatMap((prefix) => list.map((item) => [...prefix, item])),
    [[]],
  )
}

export function permutations<T>(items: readonly T[]): T[][] {
  if (items.length <= 1) return [items.slice()]
  const result: T[][] = []
  items.forEach((item, index) => {
    const rest = [...items.slice(0, index), ...items.slice(index + 1)]
    for (const perm of permutations(rest)) {
      result.push([item, ...perm])
    }
  })
  return result
}

export function pairwise<T extends Record<string, readonly unknown[]>>(
  factors: T,
): Array<{ [K in keyof T]: T[K][number] }> {
  const keys = Object.keys(factors) as Array<keyof T>
  if (keys.length === 0) return []
  if (keys.length === 1) {
    return factors[keys[0]].map((value) => ({ [keys[0]]: value })) as Array<{
      [K in keyof T]: T[K][number]
    }>
  }
  const rows: Array<Record<string, unknown>> = []
  const seen = new Set<string>()
  for (let i = 0; i < keys.length; i += 1) {
    for (let j = i + 1; j < keys.length; j += 1) {
      for (const left of factors[keys[i]]) {
        for (const right of factors[keys[j]]) {
          const row: Record<string, unknown> = {}
          for (const key of keys) {
            row[key as string] = factors[key][0]
          }
          row[keys[i] as string] = left
          row[keys[j] as string] = right
          const stamp = JSON.stringify(row)
          if (!seen.has(stamp)) {
            seen.add(stamp)
            rows.push(row)
          }
        }
      }
    }
  }
  return rows as Array<{ [K in keyof T]: T[K][number] }>
}
