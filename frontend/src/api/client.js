import axios from 'axios'

// Honour VITE_API_URL so the same build can point at any backend
// (deployment, demo machine, tunnelled URL)
export const baseURL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const client = axios.create({
  baseURL,
  headers: {
    'Content-Type': 'application/json',
  },
})

export default client

export async function waitForServer() {
  while (true) {
    try {
      const { data } = await client.get('/video/model-status')
      if (data.status === 'loaded') return
    } catch { /* server not up yet — keep polling */ }
    await new Promise(r => setTimeout(r, 2000))
  }
}
