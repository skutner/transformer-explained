// Size presets for the tiny GPT playground, chosen by the milestone-0 speed
// measurement (PLAN.md section 15): on the Mac, in Node and in a Chrome worker,
// each preset gets validation loss on Tiny Shakespeare below 2.0 nats/character
// well inside 5 minutes. The playground's on-device speed test suggests the
// largest preset this device can train to that point in about 5 minutes.
//
// stepsToTarget: steps the measurement needed to reach validation loss 2.0
// (rounded up), used to estimate time-to-target from a device's measured speed.

export const SIZE_PRESETS = {
  small:  { dModel: 32, nLayers: 2, nHeads: 4, contextLength: 64, batch: 16, lr: 5e-3, minLr: 5e-4, warmupSteps: 50, totalSteps: 6000, stepsToTarget: 950 },
  medium: { dModel: 48, nLayers: 2, nHeads: 4, contextLength: 64, batch: 16, lr: 3e-3, minLr: 3e-4, warmupSteps: 50, totalSteps: 3500, stepsToTarget: 700 },
  large:  { dModel: 64, nLayers: 3, nHeads: 4, contextLength: 64, batch: 16, lr: 3e-3, minLr: 3e-4, warmupSteps: 50, totalSteps: 3000, stepsToTarget: 600 },
};

// The playground starts small (safe on any phone); its speed test suggests a larger size when the device is fast.
export const DEFAULT_SIZE = 'small';
export const SIZE_ORDER = ['small', 'medium', 'large'];

/** Pick the largest preset whose estimated time to the target fits the budget. */
export function suggestPreset(stepsPerSecBySize, budgetSeconds = 300) {
  let pick = 'small';
  for (const name of SIZE_ORDER) {
    const sps = stepsPerSecBySize[name];
    if (sps && SIZE_PRESETS[name].stepsToTarget / sps <= budgetSeconds) pick = name;
  }
  return pick;
}
