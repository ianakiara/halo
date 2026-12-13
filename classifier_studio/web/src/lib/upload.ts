export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

export function checkUploadSources(shape?: string, evaluation?: string) {
  if (!shape?.trim() || !evaluation?.trim()) throw new Error("Add both Shape / train and Sealed eval JSONL.");
  if (shape.trim() === evaluation.trim()) throw new Error("Shape and sealed eval sources must be separate.");
  return { shape, evaluation };
}

// Read only the structure for the local confirmation. The service owns label validation.
export function checkUpload(contents: string): number {
  if (new Blob([contents]).size > MAX_UPLOAD_BYTES) throw new Error("Choose a file of 25 MB or less.");
  let count = 0;
  for (const [i, line] of contents.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    let row: unknown;
    try { row = JSON.parse(line); }
    catch { throw new Error("Invalid JSON on line " + (i + 1) + ". Use one object per line."); }
    if (!row || Array.isArray(row) || typeof row !== "object") {
      throw new Error("Line " + (i + 1) + " must be one JSON object. See the Halo template.");
    }
    count++;
  }
  if (!count) throw new Error("This file is empty. Choose a JSONL file or paste your data.");
  if (count < 2) throw new Error("Add at least two labeled rows to this dataset.");
  return count;
}

