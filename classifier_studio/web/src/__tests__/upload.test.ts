import { describe, expect, it } from "vitest";
import { checkUpload, MAX_UPLOAD_BYTES } from "../lib/upload";

describe("Task upload", () => {
  const row = '{"body":"Example","category":"billing"}';

  it("counts only objects and leaves custom field names for task settings", () => {
    expect(checkUpload(row + "\r\n\r\n" + row + "\n")).toBe(2);
  });

  it("reports the original line number without including the evaluation text", () => {
    expect(() => checkUpload(row + "\n\nprivate value")).toThrow(
      /^Invalid JSON on line 3\. Use one object per line\.$/,
    );
  });

  it("catches empty or single-row input before task creation", () => {
    expect(() => checkUpload(" \n ")).toThrow(/empty/);
    expect(() => checkUpload(row)).toThrow(/two labeled rows/);
  });

  it("rejects arrays and primitive values instead of counting them as examples", () => {
    for (const bad of ["[]", "1", "null", '"line"']) {
      expect(() => checkUpload(row + "\n" + bad)).toThrow(/Line 2 must be one JSON object/);
    }
  });

  it("enforces the same byte limit on pasted data and selected files", () => {
    expect(() => checkUpload("ü".repeat(MAX_UPLOAD_BYTES / 2 + 1))).toThrow(/25 MB/);
  });
});
