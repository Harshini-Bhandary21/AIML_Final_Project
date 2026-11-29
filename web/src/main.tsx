import React from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import { Toaster } from './components/ui'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <React.StrictMode><BrowserRouter><Toaster><App /></Toaster></BrowserRouter></React.StrictMode>
)
