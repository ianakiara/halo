import {sample as sample} from "../examples"
import {demo, training} from "../inbox/data"
import {fit, labels} from "../inbox/fit"

// The comparison here is ONE ending per pair. budget.scores contains
// paired deltas for BOTH endings instead. Keep only singleEndingVsDirect.
export const comparisons = {
  20: sample.vs20,
  25: {wins: 15, ties: 1, losses: 4, meanDeltaPP: 4.17, conditional95PP: [-1.17, 9.42]},
  30: {wins: 10, ties: 3, losses: 7, meanDeltaPP: 2.08, conditional95PP: [-3.67, 7.75]},
  35: {wins: 10, ties: 1, losses: 9, meanDeltaPP: -0.75, conditional95PP: [-6.50, 4.92]},
  50: {wins: 3, ties: 3, losses: 14, meanDeltaPP: -6.33, conditional95PP: [-12.25, -0.58]},
}

export type Budget = keyof typeof comparisons
export const budgets = Object.keys(comparisons).map(Number) as Budget[]
export const checkCount = sample.check.length
export const practiceMean = sample.single
export const bothMean = sample.mixed
export const directMean = (n: Budget) => sample.curve.find(row => row.n === n)!.correct

export type Outcome = "correct" | "miss" | "fix" | "loss"

function replayFirstDraw() {
  const project = demo()
  const before = fit(project.start)
  const after = fit(training(project))
  const checks = project.check.map(({label, text}) => {
    const first = before(text).label === label
    const second = after(text).label === label
    const outcome: Outcome = first ? (second ? "correct" : "loss") : (second ? "fix" : "miss")
    return {label, first, second, outcome}
  })
  const byTopic = labels(project.start).map(label => ({
    name: label[0].toUpperCase() + label.slice(1),
    checks: checks.filter(row => row.label === label),
  }))
  const count = (outcome: Outcome) => checks.filter(row => row.outcome === outcome).length
  return {byTopic, correct: count("correct"), miss: count("miss"), fixes: count("fix"), losses: count("loss")}
}

// Run the same two browser fits once, when this route is loaded. Only
// per-topic outcomes reach the chart. The conversation text stays local.
export const firstDraw = replayFirstDraw()
