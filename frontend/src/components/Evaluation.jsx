import { useState, useEffect } from 'react'
import { Alert, Badge, Button, Paper } from '@mantine/core'
import { getEvaluation, runEvaluation } from '../api.js'
import styles from './Evaluation.module.css'

const METRICS = [
  { key: 'context_precision', label: 'Context Precision', icon: '01' },
  { key: 'context_recall', label: 'Context Recall', icon: '02' },
  { key: 'faithfulness', label: 'Faithfulness', icon: '03' },
  { key: 'answer_relevancy', label: 'Answer Relevancy', icon: '04' },
]

export default function Evaluation() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')

  const fetchData = async () => {
    setLoading(true)
    setError('')
    try { setData(await getEvaluation()) }
    catch (e) { setData({ error: e.message }); setError(e.message) }
    finally { setLoading(false) }
  }

  useEffect(() => { fetchData() }, [])

  const handleRun = async () => {
    setRunning(true)
    setError('')
    try { await runEvaluation(); await fetchData() }
    catch (e) { setError(e.message) }
    finally { setRunning(false) }
  }

  if (loading) return <Paper className={styles.loading} withBorder>Loading evaluation data...</Paper>

  const baseline = data?.baseline || {}
  const regression = data?.regression_report || {}
  const isDegraded = regression.regression_detected

  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <div>
          <div className={styles.eyebrow}>QUALITY MONITORING</div>
          <h2 className={styles.title}>Evaluation metrics</h2>
        </div>
        <Badge className={styles.badge} color={isDegraded ? 'red' : 'teal'} variant="light">
          {isDegraded ? 'DEGRADED' : 'HEALTHY'}
        </Badge>
      </div>

      <div className={styles.metricsGrid}>
        {METRICS.map(({ key, label, icon }) => {
          const val = baseline[key]
          const pct = val != null ? Math.round(val * 100) : null
          const degraded = regression.degraded_metrics?.[key]
          return (
            <Paper key={key} className={`${styles.metricCard} ${degraded ? styles.metricDegraded : ''}`} withBorder>
              <div className={styles.metricIcon}>{icon}</div>
              <div className={styles.metricLabel}>{label}</div>
              <div className={styles.metricValue}>{pct != null ? `${pct}%` : 'N/A'}</div>
              {degraded && (
                <div className={styles.dropBadge}>↓ {(degraded.drop * 100).toFixed(1)}% drop</div>
              )}
              {pct != null && (
                <div className={styles.bar}>
                  <div className={styles.fill} style={{ width: `${pct}%` }} />
                </div>
              )}
            </Paper>
          )
        })}
      </div>

      {regression.summary && (
        <Paper className={`${styles.summaryBox} ${isDegraded ? styles.summaryDegraded : styles.summaryOk}`} withBorder>
          {regression.summary}
        </Paper>
      )}

      <div className={styles.actions}>
        <Button className={styles.runBtn} color="teal" onClick={handleRun} loading={running}>
          Run RAGAS evaluation
        </Button>
        <Button className={styles.refreshBtn} variant="default" onClick={fetchData} loading={loading}>
          Refresh
        </Button>
      </div>

      {error && <Alert className={styles.error} color="red" variant="light" title="Evaluation could not be completed">{error}</Alert>}

      {!data?.baseline && (
        <Paper className={styles.noBaseline} withBorder>
          No baseline established yet. Run an evaluation to create one.
        </Paper>
      )}
    </div>
  )
}
