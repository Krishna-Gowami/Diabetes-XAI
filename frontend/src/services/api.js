"""
Frontend API service — centralised axios calls.
Usage: import api from './services/api'
"""
// src/services/api.js

import axios from 'axios'

const BASE = '/api'

const client = axios.create({
  baseURL: BASE,
  timeout: 15_000,
  headers: { 'Content-Type': 'application/json' },
})

// Response interceptor — log errors
client.interceptors.response.use(
  r => r,
  err => {
    console.error('[API Error]', err?.response?.status, err?.response?.data)
    return Promise.reject(err)
  }
)

const api = {
  predict: (patientData) => client.post('/predict', patientData),
  health:  ()           => client.get('/health'),
  modelInfo: ()         => client.get('/model-info'),
}

export default api
