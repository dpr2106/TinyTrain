import { Check, Copy } from 'lucide-react'
import { useState, type JSX } from 'react'
import { toast } from 'sonner'

export default function CopyButton({
  value,
  label = 'Copy',
  className = ''
}: {
  value: string
  label?: string
  className?: string
}): JSX.Element {
  const [copied, setCopied] = useState(false)

  const copy = async (): Promise<void> => {
    try {
      await window.tinytrain.copyText(value)
      setCopied(true)
      toast.success('Copied', { description: label })
      window.setTimeout(() => setCopied(false), 1500)
    } catch (err) {
      toast.error('Copy failed', { description: String(err) })
    }
  }

  return (
    <button
      type="button"
      className={`icon-button copy-button ${className}`.trim()}
      title={`Copy ${label.toLowerCase()}`}
      aria-label={`Copy ${label.toLowerCase()}`}
      onClick={() => void copy()}
    >
      {copied ? <Check size={13} /> : <Copy size={13} />}
    </button>
  )
}
