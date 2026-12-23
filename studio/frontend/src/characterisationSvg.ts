// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Characterisation SVG export

import { stringifyStudioJson } from "./studioJson";
import type { CharacterizeResponse } from "./api/types";
import {
  characterisationCurrentUnit,
  characterisationDomain,
  characterisationDrive,
  characterisationNumber,
  characterisationSamples,
  characterisationSegments,
  characterisationThreshold,
} from "./characterisationPresentation";
import { characterizeRequestConfig, type CharacterizeRequestInput } from "./characterizeStoreState";
import { escapeSvgText } from "./simulationExports";

/**
 * Export the displayed f-I curve with its missing points and sampled interval.
 *
 * @param result - The characterisation shown by the workbench.
 * @param experiment - What it was asked for: the model with its parameters, and the drive.
 * @returns A standalone SVG with the observations in its metadata.
 */
export function characterisationSvg(result: CharacterizeResponse, experiment: CharacterizeRequestInput): string {
  const samples = characterisationSamples(result);
  const domain = characterisationDomain(samples);
  const threshold = characterisationThreshold(result);
  const unit = characterisationCurrentUnit(result);
  const min = samples[0]?.current ?? 0;
  const max = samples[samples.length - 1]?.current ?? min + 1;
  const maxRate = Math.max(result.max_rate ?? 0, 1);
  const x = (current: number): number => 74 + ((current - min) / (max - min || 1)) * 688;
  const y = (rate: number): number => 330 - (rate / maxRate) * 206;
  const segments = characterisationSegments(samples).map((segment) =>
    `<polyline points="${segment.map(([current, rate]) => `${x(current)},${y(rate)}`).join(" ")}" fill="none" stroke="#15698f"/>`,
  );
  const points = samples.map((sample) => {
    const position = x(sample.current);
    const notice = escapeSvgText([sample.status, sample.reason].filter(Boolean).join(" · "));
    if (sample.status === "measured") {
      return `<circle cx="${position}" cy="${y(sample.rate)}" r="3" fill="#15698f" data-sample-status="measured"><title>${sample.rate} Hz</title></circle>`;
    }
    const marks = {
      refused: { path: `M${position},106v7`, color: "#a34700" },
      failed: { path: `M${position},106v7 M${position - 3},109h6`, color: "#a62520" },
      unverified: { path: `M${position - 3},109h6`, color: "#536574" },
    };
    const status = sample.status;
    const { path, color } = marks[status];
    return `<path d="${path}" stroke="${color}" data-sample-status="${status}"><title>${notice}</title></path>`;
  });
  const name = escapeSvgText(experiment.selectedModelName), drive = characterisationDrive(result, experiment);
  const metadata = escapeSvgText(stringifyStudioJson({
    experiment: characterizeRequestConfig(experiment),
    unit, threshold: result.threshold ?? null, samples, sensitivity: result.sensitivity ?? [],
    contract: result.contract ?? null, base_run: result.base_run ?? null,
    randomness: result.randomness,
  }));
  return [
    '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="430" viewBox="0 0 820 430">',
    `<title>Model characterisation of ${name}, f-I curve</title>`,
    `<desc>${escapeSvgText(`${drive}. ${domain}. Sampled onset: ${threshold}. Vertical marks indicate refused samples, crosses indicate failed samples and dashes indicate unverified samples.`)}</desc>`,
    `<metadata>${metadata}</metadata>`,
    '<rect width="820" height="430" fill="#fff"/>',
    '<g fill="#17242e" font-family="sans-serif" font-size="14">',
    `<text x="30" y="32" font-size="20">Model characterisation: ${name}</text>`,
    `<text x="30" y="58">${escapeSvgText(drive)}</text>`,
    `<text x="30" y="82">${escapeSvgText(`Sampled onset: ${threshold}`)}</text>`,
    `<text x="30" y="412">${escapeSvgText(domain)}</text>`,
    '<text x="22" y="115">Rate (Hz)</text>',
    `<text x="65" y="129" text-anchor="end">${characterisationNumber(maxRate)}</text>`,
    '<text x="65" y="334" text-anchor="end">0</text>',
    `<text x="74" y="352">${characterisationNumber(min)}</text>`,
    `<text x="762" y="352" text-anchor="end">${characterisationNumber(max)}</text>`,
    `<text x="418" y="385" text-anchor="middle">${escapeSvgText(`Current (${unit})`)}</text>`,
    '</g>',
    '<path d="M74 124 V330 H762" fill="none" stroke="#3d505d"/>',
    ...segments, ...points, "</svg>",
  ].join("\n");
}
