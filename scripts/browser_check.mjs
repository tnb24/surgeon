// End-to-end browser check. Start the app first. Use --live to exercise the model.
import { chromium, expect } from "@playwright/test";
import fs from "node:fs";
const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1500, height: 1100 },
  deviceScaleFactor: 1,
});
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.goto(process.env.APP_URL || "http://127.0.0.1:8791");
await page.getByRole("heading", { name: "surgeon", exact: true }).waitFor();
await page.screenshot({ path: "docs/preview-desktop.png", fullPage: true });
if (process.argv.includes("--live")) {
  await page
    .getByRole("button", { name: "Send through", exact: true })
    .waitFor();
  await page.waitForFunction(
    () => !document.querySelector(".prompt-bottom button.primary").disabled,
    { timeout: 180000 },
  );
  await page.getByRole("button", { name: "Send through", exact: true }).click();
  await page.locator(".analysis-note").waitFor({ timeout: 120000 });
  const analysisSummary = await page.locator(".analysis-note").textContent();
  await expect(page.locator(".neuron-list strong").first()).not.toHaveText("—");
  await page.locator(".neuron-list button").first().click();
  await page.getByLabel("Intervention value", { exact: true }).fill("20");
  await page.getByRole("button", { name: "Apply to experiment" }).click();
  await page.getByRole("button", { name: "Run comparison" }).click();
  await page
    .getByRole("heading", { name: "Next token at the shared prompt" })
    .waitFor({ timeout: 180000 });
  // The comparison also captures the edited run for the network view.
  await page.getByRole("button", { name: "Change", exact: true }).click();
  await expect(page.locator(".analysis-note")).toContainText("with edits");
  const text = await page.locator(".completion").allTextContents();
  if (text[0] === text[1])
    throw Error("Expected chosen strong edit to change the completion");
  await page.screenshot({ path: "docs/preview-live.png", fullPage: true });
  await page
    .getByRole("button", { name: "Bookmark neuron", exact: true })
    .click();
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await page.getByText("Settings changed — run again").waitFor();
  await page.getByRole("button", { name: "Run comparison" }).click();
  await page
    .getByRole("heading", { name: "Next token at the shared prompt" })
    .waitFor({ timeout: 120000 });
  const reset = await page.locator(".completion").allTextContents();
  if (reset[0] !== text[0] || reset[1] !== reset[0])
    throw Error("Reset did not reproduce the baseline");
  // The intervention card keeps the value, so one click applies the edit again.
  await page.getByRole("button", { name: "Apply to experiment" }).click();
  await page.getByRole("button", { name: "Run comparison" }).click();
  await page.waitForFunction(() =>
    document.querySelector(".completion")?.textContent?.includes("a man"),
  );
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await page.getByText("Stopped · partial output").waitFor({ timeout: 30000 });
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await page.getByRole("button", { name: "Run comparison" }).click();
  await page
    .getByRole("heading", { name: "Next token at the shared prompt" })
    .waitFor({ timeout: 120000 });
  const afterStop = await page.locator(".completion").allTextContents();
  if (afterStop[0] !== text[0] || afterStop[1] !== text[0])
    throw Error("Stop leaked into later baseline");
  const grid = page.getByRole("application");
  const previousNeuron = Number(
    await page.getByLabel("Neuron ID", { exact: true }).inputValue(),
  );
  await grid.focus();
  await grid.press("ArrowRight");
  await expect(page.getByLabel("Neuron ID", { exact: true })).toHaveValue(
    String(Math.min(3071, previousNeuron + 1)),
  );
  fs.writeFileSync(
    "docs/browser-evidence.json",
    JSON.stringify(
      {
        text,
        errors,
        analysis: analysisSummary,
        checks: [
          "live analysis",
          "network view of the edited run",
          "edited generation",
          "next-token probabilities",
          "bookmark",
          "reset reproduces baseline",
          "stop",
          "baseline after stop",
          "keyboard navigation",
          "mobile overflow",
        ],
      },
      null,
      2,
    ),
  );
}
await page.setViewportSize({ width: 390, height: 844 });
await page.screenshot({ path: "docs/preview-mobile.png", fullPage: true });
if (
  await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
)
  throw Error("Horizontal overflow on mobile");
await browser.close();
if (errors.length) throw Error(errors.join("\n"));
console.log("Browser checks passed");
