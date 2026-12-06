import { useState } from 'react'
import Chat from './components/Chat.jsx'
import Health from './components/Health.jsx'
import Evidence from './components/Evidence.jsx'
import Evaluation from './components/Evaluation.jsx'
import styles from './App.module.css'

const TABS = ['Chat', 'Health', 'Evaluation', 'Evidence']

export default function App() {
  const [activeTab, setActiveTab] = useState('Chat')

  return (
    <div className={styles.app}>
      <header className={styles.header}>
        <div className={styles.logo}>
          <span className={styles.brandMark} aria-hidden="true">
            <svg viewBox="0 0 36 36" fill="none">
              <path d="M18 4 29 8v9c0 7-5 11-11 15-6-4-11-8-11-15V8l11-4Z" />
              <path d="m12.5 18 3.5 3.5 7.5-8" />
            </svg>
          </span>
          <span className={styles.title}>HealRAG</span>
        </div>
        <nav className={styles.nav} aria-label="Main navigation">
          {TABS.map(tab => (
            <button
              key={tab}
              className={`${styles.navBtn} ${activeTab === tab ? styles.active : ''}`}
              onClick={() => setActiveTab(tab)}
              aria-current={activeTab === tab ? 'page' : undefined}
            >
              {tab}
            </button>
          ))}
        </nav>
      </header>
      <main className={styles.main}>
        {activeTab === 'Chat' && <Chat />}
        {activeTab === 'Health' && <Health />}
        {activeTab === 'Evaluation' && <Evaluation />}
        {activeTab === 'Evidence' && <Evidence />}
      </main>
    </div>
  )
}
