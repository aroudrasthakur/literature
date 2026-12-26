type Schema = {
  readonly type?: string | readonly string[]
  readonly const?: unknown
  readonly enum?: readonly unknown[]
  readonly required?: readonly string[]
  readonly properties?: Record<string, Schema>
  readonly additionalProperties?: boolean
  readonly items?: Schema
  readonly minItems?: number
  readonly maxItems?: number
  readonly minLength?: number
  readonly minimum?: number
}

function typeOf(value: unknown): string {
  if (value === null) return 'null'
  if (Array.isArray(value)) return 'array'
  return typeof value
}

export function validateSchema(
  value: unknown,
  schema: Schema,
  path = '$',
): string[] {
  const errors: string[] = []
  if (schema.const !== undefined && value !== schema.const) {
    errors.push(`${path} must equal ${JSON.stringify(schema.const)}`)
  }
  if (schema.enum && !schema.enum.includes(value)) {
    errors.push(`${path} is not an allowed value`)
  }
  if (schema.type) {
    const allowed = Array.isArray(schema.type) ? schema.type : [schema.type]
    const actual = typeOf(value)
    const matches = allowed.some((entry) => {
      if (entry === 'integer') {
        return typeof value === 'number' && Number.isInteger(value)
      }
      return entry === actual
    })
    if (!matches) {
      errors.push(`${path} expected ${allowed.join('|')}`)
      return errors
    }
  }
  if (typeof value === 'string' && schema.minLength !== undefined) {
    if (value.length < schema.minLength) {
      errors.push(`${path} is shorter than ${schema.minLength}`)
    }
  }
  if (typeof value === 'number' && schema.minimum !== undefined) {
    if (value < schema.minimum) errors.push(`${path} is below minimum`)
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) {
      errors.push(`${path} has too few items`)
    }
    if (schema.maxItems !== undefined && value.length > schema.maxItems) {
      errors.push(`${path} has too many items`)
    }
    if (schema.items) {
      value.forEach((item, index) => {
        errors.push(
          ...validateSchema(item, schema.items as Schema, `${path}[${index}]`),
        )
      })
    }
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const record = value as Record<string, unknown>
    for (const key of schema.required ?? []) {
      if (!(key in record)) errors.push(`${path}.${key} is required`)
    }
    if (schema.properties) {
      for (const [key, child] of Object.entries(schema.properties)) {
        if (key in record) {
          errors.push(...validateSchema(record[key], child, `${path}.${key}`))
        }
      }
    }
    if (schema.additionalProperties === false && schema.properties) {
      for (const key of Object.keys(record)) {
        if (!(key in schema.properties)) {
          errors.push(`${path}.${key} is not allowed`)
        }
      }
    }
  }
  return errors
}
