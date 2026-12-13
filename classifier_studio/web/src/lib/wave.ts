import type { StudioClient } from "./api";
import type { WaveStatus } from "../types/studio";

export const waveIsActive = (wave: WaveStatus) => wave.status === "queued" || wave.status === "running";

export function watchWave(
  client: StudioClient,
  initial: WaveStatus,
  onStatus: (wave: WaveStatus) => void,
  onTerminal: (signal: AbortSignal) => void,
  onPollError: (error: unknown) => void,
) {
  const { task_id, wave_id } = initial;
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout>;

  function schedule() {
    timer = setTimeout(async () => {
      let wave: WaveStatus;
      try {
        wave = await client.getWave(task_id, wave_id, controller.signal);
      } catch (error) {
        if (controller.signal.aborted) return;
        onPollError(error);
        schedule();
        return;
      }
      if (controller.signal.aborted) return;
      onStatus(wave);
      if (waveIsActive(wave)) schedule();
      else onTerminal(controller.signal);
    }, 2000);
  }

  if (waveIsActive(initial)) schedule();
  else onTerminal(controller.signal);
  return () => {
    clearTimeout(timer);
    controller.abort();
  };
}
