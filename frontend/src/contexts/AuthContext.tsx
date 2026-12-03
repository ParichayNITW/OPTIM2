import React, { createContext } from 'react'
import type { User } from '../types'

interface AuthContextValue {
  user: User | null
  isLoading: boolean
  login: (email: string, password: string) => Promise<void>
  register: (email: string, password: string, name?: string) => Promise<void>
  logout: () => void
}

const stubUser: User = { id: 1, email: 'local@pipeline-optima', name: 'Local User', created_at: '' }

const noop = async () => {}

export const AuthContext = createContext<AuthContextValue>({
  user: stubUser,
  isLoading: false,
  login: noop,
  register: noop,
  logout: () => {},
})

export function AuthProvider({ children }: { children: React.ReactNode }) {
  return (
    <AuthContext.Provider value={{ user: stubUser, isLoading: false, login: noop, register: noop, logout: () => {} }}>
      {children}
    </AuthContext.Provider>
  )
}
