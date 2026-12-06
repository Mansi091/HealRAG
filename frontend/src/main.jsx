import React from 'react'
import ReactDOM from 'react-dom/client'
import { MantineProvider, createTheme } from '@mantine/core'
import App from './App.jsx'
import '@mantine/core/styles.css'
import './index.css'

const theme = createTheme({
  primaryColor: 'teal',
  defaultRadius: 'md',
  fontFamily: 'Inter, ui-sans-serif, system-ui, sans-serif',
  headings: {
    fontFamily: 'Inter, ui-sans-serif, system-ui, sans-serif',
  },
  colors: {
    teal: [
      '#e7fff8',
      '#c8f9e9',
      '#9cf0d6',
      '#73e0c1',
      '#4dd0ac',
      '#35bf9a',
      '#25a984',
      '#1b896b',
      '#146b54',
      '#0e4b3b',
    ],
  },
})

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <MantineProvider theme={theme} forceColorScheme="light">
      <App />
    </MantineProvider>
  </React.StrictMode>
)
