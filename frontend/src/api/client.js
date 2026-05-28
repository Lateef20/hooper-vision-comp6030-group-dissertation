import axios from 'axios'

const client = axios.create({
  baseURL: `http://${window.location.hostname}:8000`,
  headers: {
    'Content-Type': 'application/json',
  },
})

export default client
