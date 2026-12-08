import { useEffect, useState } from 'react'
import { ArrowRight, CircleHelp } from 'lucide-react'
import type { ClarificationInterrupt, ResumeBody } from '../../api/contracts'

type Props = {
  interrupt: ClarificationInterrupt
  busy: boolean
  onSubmit: (body: ResumeBody) => Promise<void>
}

export function ClarificationForm({ interrupt, busy, onSubmit }: Props) {
  const [answers, setAnswers] = useState(
    interrupt.questions.map((question) => ({ question, answer: '', selected: true })),
  )
  const [notes, setNotes] = useState('')

  useEffect(() => {
    setAnswers(interrupt.questions.map((question) => ({ question, answer: '', selected: true })))
    setNotes('')
  }, [interrupt])

  return (
    <section className="review-panel" aria-labelledby="clarification-title">
      <div className="review-heading">
        <span className="review-icon">
          <CircleHelp size={21} />
        </span>
        <div>
          <span className="eyebrow">研究前确认 · 第一步</span>
          <h2 id="clarification-title">补充研究边界</h2>
          <p>回答与你相关的问题。没有需要补充的内容，也可以直接继续。</p>
        </div>
      </div>
      <form
        onSubmit={(event) => {
          event.preventDefault()
          void onSubmit({ kind: 'clarification', answers, additional_notes: notes })
        }}
      >
        <div className="question-list">
          {answers.map((item, index) => (
            <div className="question-item" key={`${item.question}-${index}`}>
              <label className="question-check">
                <input
                  type="checkbox"
                  checked={item.selected}
                  onChange={(event) =>
                    setAnswers(
                      answers.map((answer, i) =>
                        i === index ? { ...answer, selected: event.target.checked } : answer,
                      ),
                    )
                  }
                />
                <span>{item.question}</span>
              </label>
              {item.selected && (
                <textarea
                  aria-label={`回答：${item.question}`}
                  value={item.answer}
                  rows={2}
                  placeholder="在这里补充你的要求或判断…"
                  onChange={(event) =>
                    setAnswers(
                      answers.map((answer, i) =>
                        i === index ? { ...answer, answer: event.target.value } : answer,
                      ),
                    )
                  }
                />
              )}
            </div>
          ))}
        </div>
        <label className="field-label" htmlFor="extra-notes">
          其他需要说明的内容
        </label>
        <textarea
          id="extra-notes"
          rows={3}
          value={notes}
          placeholder="例如：时间范围、行业口径、希望重点比较的对象"
          onChange={(event) => setNotes(event.target.value)}
        />
        <div className="review-actions">
          <button className="button button-primary" disabled={busy}>
            继续生成研究计划 <ArrowRight size={17} />
          </button>
        </div>
      </form>
    </section>
  )
}
