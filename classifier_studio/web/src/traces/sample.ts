export const guide = [
  "Export CSV with a header or JSONL with one object per line. Include 30 or more independent tasks, preferably 50 or more. The limits are 3 MB, 1,000 rows and 300,000 input characters.",
  "Use a unique task_id and the original text for each request. For chat logs, only the first user message is used as input. Keep private details, answers and reasoning out of the request.",
  "Put your old model’s short decision in prediction. For an accuracy check, supply an independent reference such as a human label or verified outcome. If you only have predictions, the result measures agreement.",
  "Use 2 to 12 labels with up to 60 characters each. Labels are lowercased. At least two labels need two unrelated tasks each. Keep IDs under 97 characters, with no spaces.",
  "Use group, case_id, trace_id, family_id or conversation_id to link related events. One original per related group counts. Duplicate IDs with different inputs or contradictory copies need correction first.",
  "Studio fixes the split by task ID and label. It targets 75% training and 25% evaluation and keeps rare singletons in training. Any extra examples must stay in training. Use new holdout data for a final test after tuning.",
]
const pairs=[
  ["I see a second charge on my bank statement.", "The tracking page stopped updating in Madrid."],
  ["Where can I print my invoice?", "Can I reroute tomorrow’s parcel to a locker?"],
  ["Can I pay with a debit card?", "The courier left a delivery notice without ringing."],
  ["Please change the company name on this receipt.", "I moved apartments after ordering. Can you update the address?"],
  ["My card was declined at checkout.", "The order shipped to my old office."],
  ["How much tax did you add?", "Can the driver leave the box at reception?"],
  ["The promo code didn’t lower my total.", "My delivery window has already passed."],
  ["I paid by transfer but my balance is outstanding.", "Will the courier call before arriving?"],
  ["My subscription renewed at the wrong price.", "How can I track the second package?"],
  ["Do you accept split payments?", "Please schedule the delivery for Friday."],
  ["Why was my account charged in euros?", "The tracking number hasn’t worked since yesterday."],
  ["Send the payment confirmation to finance.", "Can I collect the parcel in person?"],
  ["Can I save two cards on this account?", "The delivery photo shows a different building."],
  ["The total on the invoice looks incorrect.", "My package is still at the sorting office."],
  ["Has my annual fee been paid?", "The driver came while I was out."],
  ["The checkout page rejected a valid voucher.", "Where is the rest of my shipment?"],
  ["I can’t download the tax receipt.", "Does shipping include weekend delivery?"],
  ["Please switch my billing cycle to monthly.", "My parcel hasn’t reached the collection point."],
  ["Which payment methods work overseas?", "Is there an estimated arrival date for this order?"],
  ["Was the duplicate payment reversed?", "My box has been in customs for a week."],
  ["I need a breakdown of the service fees.", "What time will the driver stop by?"],
  ["Is my credit card information up to date?", "The tracking link says my street doesn’t exist."],
  ["Can I add a purchase order number to the invoice?", "Why did the courier send the parcel back?"],
  ["Our discount is missing from this bill.", "How do I reschedule a missed drop-off?"],
  ["I was billed after cancelling.", "Did both items ship together?"],
]
export const exampleCSV=["task_id,text,prediction,reference,reference_source",...pairs.flat().map((text,i)=>{
  const reference=i%2?"delivery":"billing", prediction=i%7?reference:i%2?"billing":"delivery"
  return ["task-"+String(i+1).padStart(3,"0"),'"'+text.replaceAll('"','""')+'"',prediction,reference,"synthetic"].join(",")
})].join("\r\n")+"\r\n"
