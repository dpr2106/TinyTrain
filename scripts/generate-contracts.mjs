#!/usr/bin/env node
// Generate TypeScript types from the JSON Schema contracts.
// Usage: node scripts/generate-contracts.mjs [--check]

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const schemaDir = join(root, 'packages', 'contracts', 'schemas', 'v1')
const outputPath = join(root, 'packages', 'contracts', 'generated', 'v1.ts')
const checkOnly = process.argv.includes('--check')

const IDENTIFIER = /^[A-Za-z_$][A-Za-z0-9_$]*$/

function quote(value) {
  return JSON.stringify(value)
}

function literal(value) {
  if (typeof value === 'string') return quote(value)
  if (value === null) return 'null'
  return String(value)
}

function indentLines(text, indent) {
  return text
    .split('\n')
    .map((line, index) => (index === 0 || line === '' ? line : indent + line))
    .join('\n')
}

function typeExpression(schema, indent) {
  if (!schema || typeof schema !== 'object') return 'unknown'
  if (schema.$ref) {
    throw new Error(`Unsupported $ref: ${schema.$ref}`)
  }
  if ('const' in schema) return literal(schema.const)
  if (Array.isArray(schema.enum)) {
    return [...new Set(schema.enum.map(literal))].join(' | ')
  }

  const unionKeywords = ['anyOf', 'oneOf']
  for (const keyword of unionKeywords) {
    if (Array.isArray(schema[keyword])) {
      const parts = schema[keyword].map((entry) => typeExpression(entry, indent))
      return [...new Set(parts)].join(' | ')
    }
  }
  if (Array.isArray(schema.allOf)) {
    return schema.allOf
      .map((entry) => typeExpression(entry, indent))
      .map((part) => (part.includes(' | ') ? `(${part})` : part))
      .join(' & ')
  }

  const declared = schema.type
  const types = Array.isArray(declared) ? declared : declared ? [declared] : null
  if (!types) {
    if (schema.properties || schema.additionalProperties) return objectExpression(schema, indent)
    return 'unknown'
  }

  const parts = types.map((type) => {
    switch (type) {
      case 'object':
        return objectExpression(schema, indent)
      case 'array': {
        const item = typeExpression(schema.items, indent)
        return item.includes(' ') ? `(${item})[]` : `${item}[]`
      }
      case 'null':
        return 'null'
      case 'integer':
      case 'number':
        return 'number'
      case 'boolean':
        return 'boolean'
      case 'string':
        return 'string'
      default:
        return 'unknown'
    }
  })
  return [...new Set(parts)].join(' | ')
}

function objectExpression(schema, indent) {
  const inner = indent + '  '
  const properties = schema.properties || {}
  const required = new Set(schema.required || [])
  const lines = []

  for (const [name, property] of Object.entries(properties)) {
    const key = IDENTIFIER.test(name) ? name : quote(name)
    const optional = required.has(name) ? '' : '?'
    const type = typeExpression(property, inner)
    lines.push(`${inner}${key}${optional}: ${type}`)
  }

  if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
    lines.push(
      `${inner}[key: string]: ${typeExpression(schema.additionalProperties, inner)}`
    )
  } else if (schema.additionalProperties === true) {
    lines.push(`${inner}[key: string]: unknown`)
  }

  if (lines.length === 0) return 'Record<string, unknown>'
  return `{\n${lines.join('\n')}\n${indent}}`
}

function declaration(name, schema) {
  const isObject =
    schema.type === 'object' ||
    (!schema.type && (schema.properties || schema.additionalProperties))
  if (isObject) {
    return `export interface ${name} ${indentLines(objectExpression(schema, ''), '')}`
  }
  return `export type ${name} = ${typeExpression(schema, '')}`
}

function generate() {
  const files = readdirSync(schemaDir)
    .filter((file) => file.endsWith('.schema.json'))
    .sort()
  const blocks = []
  const names = new Set()

  for (const file of files) {
    const schema = JSON.parse(readFileSync(join(schemaDir, file), 'utf8'))
    const name = String(schema.title || file.replace('.schema.json', ''))
    if (!IDENTIFIER.test(name)) {
      throw new Error(`Invalid TypeScript name ${name} in ${file}`)
    }
    if (names.has(name)) {
      throw new Error(`Duplicate contract title ${name}`)
    }
    names.add(name)
    blocks.push(declaration(name, schema))
  }

  const header = [
    '// Generated from packages/contracts/schemas/v1 by scripts/generate-contracts.mjs.',
    '// Do not edit by hand. Run: pnpm generate:contracts',
    ''
  ].join('\n')
  return `${header}${blocks.join('\n\n')}\n`
}

const output = generate()

if (checkOnly) {
  let existing = ''
  try {
    existing = readFileSync(outputPath, 'utf8')
  } catch {
    existing = ''
  }
  if (existing !== output) {
    console.error(
      'Contract types are stale. Run `pnpm generate:contracts` and commit the result.'
    )
    process.exit(1)
  }
  console.log('Contract types are up to date.')
} else {
  mkdirSync(dirname(outputPath), { recursive: true })
  writeFileSync(outputPath, output)
  console.log(`Wrote ${outputPath}`)
}
