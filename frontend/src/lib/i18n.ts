import { createContext, useContext, useEffect, useState } from 'react'

export type Language = 'zh-CN' | 'en'
export type Text = (source: string, en?: string) => string
const chinese: Text = (source) => source
export const LanguageContext = createContext<Text>(chinese)
export const useText = () => useContext(LanguageContext)

function readLanguage(): Language {
  try {
    return localStorage.getItem('studio.language') === 'en' ? 'en' : 'zh-CN'
  } catch {
    return 'zh-CN'
  }
}

export function useLanguage() {
  const [language, setLanguage] = useState(readLanguage)
  const [english, setEnglish] = useState<Text>()
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (language === 'en' && !english) {
      setFailed(false)
      import('./messages').then(({ toEnglish }) => setEnglish(() => toEnglish)).catch(() => {
        setLanguage('zh-CN')
        setFailed(true)
      })
      return
    }
    document.documentElement.lang = language
    try {
      localStorage.setItem('studio.language', language)
    } catch {
      // 浏览器禁用本地存储时仍可在当前页面切换语言。
    }
  }, [language, english])

  return { language, setLanguage, failed, t: language === 'en' && english ? english : chinese }
}
