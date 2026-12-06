import { useState, useEffect } from 'react'
import { Badge, Button, Paper } from '@mantine/core'
import { getHealth, triggerRecovery } from '../api.js'
import styles from './Health.module.css'

export default function Health() {
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)
  const [recovering, setRecovering] = useState(false)
  const [recoveryResult, setRecoveryResult] = useState(null)

  const fetchHealth = async () => {
    setLoading(true)
    try { setHealth(await getHealth()) }
    catch (e) { setHealth({ status: 'ERROR', summary: e.message }) }
    finally { setLoading(false) }
  }

  useEffect(() => { fetchHealth() }, [])

  const handleRecover = async () => {
    setRecovering(true)
    try { setRecoveryResult(await triggerRecovery()) }
    catch (e) { setRecoveryResult({ error: e.message }) }
    finally { setRecovering(false); fetchHealth() }
  }

  if (loading) return <Paper className={styles.loading} withBorder>Checking system health...</Paper>

  const isHealthy = health?.status === 'HEALTHY'

  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <div>
          <div className={styles.eyebrow}>SYSTEM OVERVIEW</div>
          <h2 className={styles.title}>System health</h2>
        </div>
        <Badge className={styles.badge} color={isHealthy ? 'teal' : 'red'} variant="light">
          {isHealthy ? 'HEALTHY' : health?.status || 'DEGRADED'}
        </Badge>
      </div>

      <Paper className={styles.summary} withBorder>{health?.summary}</Paper>

      <div className={styles.grid}>
        {Object.entries(health?.diagnostics || {}).map(([key, val]) => (
          <Paper key={key} className={styles.card} withBorder>
            <div className={styles.cardKey}>{key.replace(/_/g, ' ')}</div>
            <div className={`${styles.cardVal} ${val === false ? styles.fail : val === true ? styles.pass : ''}`}>
              {typeof val === 'boolean' ? (val ? 'Ready' : 'Needs attention') : String(val)}
            </div>
          </Paper>
        ))}
      </div>

      {!isHealthy && (
        <Button className={styles.recoverBtn} color="yellow" variant="light" onClick={handleRecover} loading={recovering}>
          Trigger recovery
        </Button>
      )}

      {recoveryResult && (
        <Paper className={styles.recoveryBox} withBorder>
          <div className={styles.recoveryTitle}>Recovery Result</div>
          <pre className={styles.recoveryPre}>{JSON.stringify(recoveryResult, null, 2)}</pre>
        </Paper>
      )}

      <Button className={styles.refreshBtn} variant="default" onClick={fetchHealth} loading={loading}>
        Refresh status
      </Button>
    </div>
  )
}
