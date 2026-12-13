import type {Row} from "./inbox/fit"

// The public checkout contains aggregate scores. Replay rows are an optional local install.
const summary = {"curve": [{"correct": 37.55, "n": 20}, {"correct": 39.6, "n": 25}, {"correct": 40.85, "n": 30}, {"correct": 42.55, "n": 35}, {"correct": 44.25, "n": 40}, {"correct": 45.25, "n": 45}, {"correct": 45.9, "n": 50}], "mixed": 41.75, "single": 42.1, "vs20": {"conditional95PP": [2.67, 12.42], "losses": 0, "meanDeltaPP": 7.58, "ties": 2, "wins": 18}}
type Inbox = typeof summary & {start: Row[], extras: Row[], check: Row[]}
type Imported = {prediction: string; reference: string; task_id: string; text: string; reference_source: string}
type Draft = {text: string; label: string; group: string; excluded: boolean; reviewed: boolean}
const assets = import.meta.glob(["./inbox/sample.json","./traceExample.json","./reviewExample.json"], {eager:true, import:"default"})
const count = Object.keys(assets).length
if (count && count !== 3) throw new Error("Incomplete example pack. Run load_examples.py again, then rebuild.")
export const hasStudy = count === 3
export const sample: Inbox = (assets["./inbox/sample.json"] as Inbox | undefined) ?? {...summary, start: [], extras: [], check: []}
export const traceExample = (assets["./traceExample.json"] as Imported[] | undefined) ?? []
export const reviewExample = (assets["./reviewExample.json"] as Draft[] | undefined) ?? []
