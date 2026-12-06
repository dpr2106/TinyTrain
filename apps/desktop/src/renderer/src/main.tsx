import React from 'react'
import ReactDOM from 'react-dom/client'

import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/jetbrains-mono'

import App from './App'
import './styles.css'

const container = document.getElementById('root')
if (!container) {
  throw new Error('root element not found')
}

ReactDOM.createRoot(container).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)
