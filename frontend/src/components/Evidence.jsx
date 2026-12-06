import { useState, useEffect } from 'react'
import { Alert, Badge, Button, Paper } from '@mantine/core'
import { getEvidence } from '../api.js'
import styles from './Evidence.module.css'

const STATUS_COLOR = { success: 'teal', active: 'blue', failed: 'red', bounded_stop: 'yellow' }

export default function Evidence() {
  const [events, setEvents] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const fetchEvents = async () => {
    setLoading(true)
    setError('')
    try {
      const data = await getEvidence(50)
      setEvents(data.events || [])
    } catch (e) { setEvents([]); setError(e.message) }
    finally { setLoading(false) }
  }

  useEffect(() => { fetchEvents() }, [])

  if (loading) return <Paper className={styles.loading} withBorder>Loading evidence journal...</Paper>

  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <div>
          <div className={styles.eyebrow}>SYSTEM ACTIVITY</div>
          <h2 className={styles.title}>Healing evidence</h2>
        </div>
        <Badge className={styles.count} color="gray" variant="light">{events.length} events</Badge>
      </div>
      <Button className={styles.refreshBtn} variant="default" onClick={fetchEvents} loading={loading}>Refresh journal</Button>

      {error && <Alert className={styles.error} color="red" variant="light" title="Evidence could not be loaded">{error}</Alert>}
      {events.length === 0 ? (
        <Paper className={styles.empty} withBorder>
          <span className={styles.emptyIcon}>✳</span>
          <strong>No healing events yet</strong>
          <span>Events will appear here when the system detects and recovers from an issue.</span>
        </Paper>
      ) : (
        <Paper className={styles.tableWrap} withBorder>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Query</th>
                <th>Failure Type</th>
                <th>Action</th>
                <th>Attempt</th>
                <th>Result</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {[...events].reverse().map((e, i) => (
                <tr key={i}>
                  <td className={styles.ts}>{e.timestamp?.slice(0, 19).replace('T', ' ')}</td>
                  <td className={styles.query} title={e.query}>{e.query?.slice(0, 30)}{e.query?.length > 30 ? '...' : ''}</td>
                  <td><span className={styles.tag}>{e.failure_type}</span></td>
                  <td>{e.action}</td>
                  <td className={styles.center}>#{e.attempt}</td>
                  <td className={styles.result}>{e.result?.slice(0, 25)}</td>
                  <td>
                    <Badge className={styles.statusBadge} color={STATUS_COLOR[e.status] || 'gray'} variant="light">
                      {e.status}
                    </Badge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Paper>
      )}
    </div>
  )
}
