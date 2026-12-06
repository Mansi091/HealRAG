import { useEffect, useRef, useState } from 'react'
import { Badge, Button, Paper, Text, Textarea } from '@mantine/core'
import { queryHealRAG, uploadDocuments } from '../api.js'
import styles from './Chat.module.css'

const SUGGESTIONS = [
  'Summarize my documents',
  'What failure modes affect RAG?',
]

function ArrowIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  )
}

export default function Chat() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [activity, setActivity] = useState('')
  const bottomRef = useRef(null)
  const fileInputRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const send = async (prompt = input) => {
    const question = prompt.trim()
    if (!question || loading) return

    setInput('')
    setMessages(prev => [...prev, { role: 'user', text: question }])
    setLoading(true)
    setActivity('Searching documents')
    try {
      const data = await queryHealRAG(question)
      setMessages(prev => [...prev, { role: 'assistant', text: data.answer, meta: data }])
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', text: `Could not complete the request. ${err.message}` }])
    } finally {
      setLoading(false)
      setActivity('')
    }
  }

  const handleKey = event => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      send()
    }
  }

  const handleUpload = async event => {
    const fileInput = event.currentTarget
    const files = Array.from(fileInput.files || [])
    if (files.length === 0 || loading) return

    setLoading(true)
    setActivity(`Uploading ${files.length} document${files.length === 1 ? '' : 's'}`)
    try {
      const result = await uploadDocuments(files)
      const filenames = result.uploaded_files.join(', ')
      setMessages(prev => [
        ...prev,
        { role: 'assistant', text: `Added ${filenames}. Indexed ${result.chunks_indexed || 0} chunks.` },
      ])
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', text: `Upload failed. ${err.message}` }])
    } finally {
      setLoading(false)
      setActivity('')
      fileInput.value = ''
    }
  }

  return (
    <div className={styles.layout}>
      <div className={styles.pageIntro}>
        <div>
          <h1 className={styles.pageTitle}>Ask your documents</h1>
          <p className={styles.pageDescription}>Upload PDF, TXT, or MD files to get started.</p>
        </div>
        <input
          ref={fileInputRef}
          className={styles.fileInput}
          type="file"
          accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
          multiple
          onChange={handleUpload}
          aria-label="Upload PDF, TXT, or Markdown documents"
        />
        <Button
          className={styles.ingestBtn}
          variant="default"
          onClick={() => fileInputRef.current?.click()}
          disabled={loading}
        >
          Upload documents
        </Button>
      </div>

      <Paper className={styles.chatCard} radius="md" withBorder>
        <div className={styles.messages} role="log" aria-live="polite">
          {messages.length === 0 && (
            <div className={styles.welcome}>
              <h2>Start with a question</h2>
              <div className={styles.suggestions}>
                {SUGGESTIONS.map(suggestion => (
                  <Button
                    key={suggestion}
                    className={styles.suggestion}
                    variant="default"
                    onClick={() => send(suggestion)}
                    disabled={loading}
                  >
                    {suggestion}
                  </Button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message, index) => (
            <div
              key={`${message.role}-${index}`}
              className={`${styles.messageRow} ${message.role === 'user' ? styles.userRow : styles.assistantRow}`}
            >
              <div className={styles.messageContent}>
                <div className={styles.messageLabel}>{message.role === 'user' ? 'You' : 'HealRAG'}</div>
                <Paper className={`${styles.bubble} ${message.role === 'user' ? styles.userBubble : styles.assistantBubble}`} radius="md">
                  <Text className={styles.messageText}>{message.text}</Text>
                </Paper>
                {message.meta && (
                  <div className={styles.messageMeta}>
                    {message.meta.sources?.length > 0 && (
                      <div className={styles.sourceList}>
                        {message.meta.sources.map((source, sourceIndex) => (
                          <Badge key={`${source.source}-${sourceIndex}`} className={styles.sourceBadge} variant="light" color="gray">
                            {source.source} · p.{source.page}
                          </Badge>
                        ))}
                      </div>
                    )}
                    <div className={styles.scoreList}>
                      <span>Retrieval {((message.meta.retrieval?.relevance_score || 0) * 100).toFixed(0)}%</span>
                      <span>Grounding {((message.meta.grounding?.score || 0) * 100).toFixed(0)}%</span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className={`${styles.messageRow} ${styles.assistantRow}`}>
              <Paper className={styles.typingBubble} radius="md">
                <span className={styles.typingDots}><i /><i /><i /></span>
                {activity}
              </Paper>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        <div className={styles.composerArea}>
          <Paper className={styles.composer} radius="md" withBorder>
            <Textarea
              className={styles.textareaRoot}
              classNames={{ input: styles.textarea }}
              value={input}
              onChange={event => setInput(event.currentTarget.value)}
              onKeyDown={handleKey}
              placeholder="Ask a question..."
              autosize
              minRows={1}
              maxRows={4}
              disabled={loading}
              aria-label="Ask a question about your documents"
            />
            <Button
              className={styles.sendBtn}
              color="teal"
              aria-label="Send question"
              onClick={() => send()}
              disabled={loading || !input.trim()}
            >
              <ArrowIcon />
            </Button>
          </Paper>
        </div>
      </Paper>
    </div>
  )
}
