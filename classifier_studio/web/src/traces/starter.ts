import {validate} from "../inbox/data"
import {parseTraces} from "./parse"
import {exampleCSV} from "./sample"
import {prepareTraces} from "./split"

// Keep the CSV template and the optional recorded study intact. This exercise
// reuses twenty fictional billing and delivery requests and adds three topics.
const additional = {
  account: [
    "I forgot my password. Where can I reset it?",
    "Can you help me close my account?",
    "The email address on my profile is out of date.",
    "How do I sign in with my work email?",
    "My account is locked after too many attempts.",
    "I need to change the phone number on my account.",
    "Can I merge my two profiles?",
    "I lost access to my old email. Can I still sign in?",
    "Where can I update my profile photo?",
    "My password reset link expired. Can I get another one?",
  ],
  refund: [
    "How long does it take for a refund to reach my card?",
    "Can I return an unopened gift without the receipt?",
    "I sent my shoes back but still have no refund.",
    "Where can I download a return label?",
    "My return was approved for only half the amount.",
    "Can I get my money back if I cancel today?",
    "Please refund the damaged item on my order.",
    "How many days do I have to return a coat?",
    "Can you refund me instead of giving me store credit?",
    "Where do I send an item back?",
  ],
  technical: [
    "The app crashes every time I tap search.",
    "The site shows a blank page on my tablet.",
    "My screen freezes when I open the menu.",
    "Why does the app keep showing an error on startup?",
    "The latest update broke the search filters.",
    "The buttons don’t work in Safari.",
    "The app won’t load on my phone.",
    "I get an error when I try to upload a photo.",
    "The website keeps refreshing while I type.",
    "My saved items stopped syncing between devices.",
  ],
}

export function starterProject() {
  const template = parseTraces(exampleCSV, "template.csv", true)
  const examples = [
    ...template.rows.slice(0, 20).map(({values}) => [values.get("text"), values.get("reference")]),
    ...Object.entries(additional).flatMap(([tag, requests]) => requests.map(text => [text, tag])),
  ]
  const jsonl = examples.map(([text, reference], i) => JSON.stringify({
    task_id: "practice-" + (i+1), text, reference, reference_source: "synthetic",
  })).join("\n")
  const {project,error} = prepareTraces(parseTraces(jsonl,"practice.jsonl",true))
  if (!project) throw Error(error || "Couldn’t open the example. Try importing the CSV template.")
  return validate(project)
}
