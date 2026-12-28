// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Browsing, filtering and grouping the model catalogue

import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { countText } from "../countText";
import { modelLabel, shortModelLabels } from "../modelShortName";
import { useStudioStore } from "../stores/studio";
import {
    fetchModelFacets,
    queryModels,
    type CatalogueQueryParams,
    type CatalogueQueryResult,
    type ModelBehavior,
    type ModelFacets,
    type ModelScanMetadata,
    type ModelSummary,
} from "../api/client";
import { startScanWhenPermitted } from "../modelScanJob";
import { useModelScanJob } from "../useModelScanJob";
import { markRender } from "../renderTiming";
import EvidenceSummaryStrip, {
    type EvidenceSummaryItem,
} from "./EvidenceSummaryStrip";
import EvidenceTierBadge, { DualAxisBadge } from "./EvidenceTierBadge";
import FailureNote from "./FailureNote";
import { failureText } from "../failureText";
import { firingPatternText } from "../firingPatternText";

/**
 * Maturity dot colours.
 *
 * Rendered as a filled dot and, for the badge row, as text on --bg-tertiary or
 * as a ground under --bg-primary text. Every value clears WCAG 2.2 AA in both
 * roles; paletteContrast.test.ts fails if a new one does not.
 */
export const MATURITY_COLORS: Record<string, string> = {
    validated: "#81c784",
    experimental: "#ffb74d",
    reference: "#4fc3f7",
};

/**
 * Live-scan firing-pattern colours.
 *
 * Same two roles as MATURITY_COLORS. `silent` is the muted text token itself,
 * referenced rather than copied so the two cannot drift apart again.
 */
export const PATTERN_COLORS: Record<string, string> = {
    tonic: "#81c784",
    bursting: "#ffb74d",
    adapting: "#4fc3f7",
    irregular: "#ce93d8",
    chaotic: "#ff5252",
    silent: "var(--text-muted)",
    single_spike: "#90a4ae",
    error: "#8c8c8c",
};

/**
 * Measured behaviour-tag colours (descriptor facet, distinct from the live scan).
 *
 * Same two roles as MATURITY_COLORS.
 */
export const BEHAVIOR_COLORS: Record<string, string> = {
    excitable: "#81c784",
    quiescent: "#8c8c8c",
    tonic: "#81c784",
    adapting: "#4fc3f7",
    bursting: "#ffb74d",
    irregular: "#ce93d8",
    chaotic: "#ff5252",
    phasic: "#90a4ae",
    "rate-coded": "#4dd0e1",
    stochastic: "#bd6ecb",
};

/**
 * The leading characters of a digest, enough to recognise it by.
 *
 * @param value - The full digest.
 * @returns Its first ten characters.
 */
function shortDigest(value: string): string {
    return value.slice(0, 10);
}

/**
 * Summarise a catalogue scan for the evidence strip.
 *
 * @param metadata - The scan's metadata, or `null` when none has run.
 * @returns One labelled item per figure, empty when there is no scan.
 */
export function buildModelScanEvidenceItems(
    metadata: ModelScanMetadata | null,
): EvidenceSummaryItem[] {
    if (!metadata) return [];
    return [
        { label: "class", value: metadata.evidence_classification },
        { label: "status", value: metadata.status },
        { label: "models", value: String(metadata.model_count) },
        { label: "errors", value: String(metadata.error_count) },
        { label: "in", value: shortDigest(metadata.input_sha256) },
        { label: "out", value: shortDigest(metadata.result_sha256) },
    ];
}

/** What the list is narrowed by once the server has answered. */
interface ModelGroupFilters {
    /**
     * The names the server's catalogue query admitted, or `null` before it has
     * answered; the server holds the one filtering rule.
     */
    matched: ReadonlySet<string> | null;
    /** A live firing pattern from this browser's own scan, which only it holds. */
    patternFilter: string;
    behaviors: Record<string, ModelBehavior>;
}

/**
 * Keep the models the catalogue query admitted and group them by family.
 *
 * Search, family, behaviour and readiness are the server's decision; only the
 * live scan pattern, which exists in this browser alone, is applied here.
 *
 * @param models - The catalogue.
 * @param filters - The admitted names and the scan pattern.
 * @returns Family name to the models in it, families with none omitted.
 */
export function filterAndGroupModels<T extends { name: string; category: string }>(
    models: T[],
    filters: ModelGroupFilters,
): Record<string, T[]> {
    const { matched, patternFilter, behaviors } = filters;
    const groups: Record<string, T[]> = Object.create(null) as Record<string, T[]>;
    for (const m of models) {
        if (matched !== null && !matched.has(m.name)) continue;
        if (patternFilter && behaviors[m.name]?.pattern !== patternFilter) continue;
        (groups[m.category] ??= []).push(m);
    }
    return groups;
}

/**
 * The option that keeps a selected family the catalogue facets no longer list.
 *
 * A family name is compared as an own key, so a name that is also an inherited
 * object property is still kept.
 *
 * @param familyCounts - The facet counts the service last answered, by family.
 * @param familyFilter - The selected family, or `""` for every family.
 * @param counted - Whether the service has answered a catalogue query at all.
 * @returns The retained option's label, or `null` when none is needed.
 */
export function retainedFamilyLabel(
    familyCounts: Record<string, number>, familyFilter: string, counted: boolean,
): string | null {
    if (familyFilter === "" || Object.hasOwn(familyCounts, familyFilter)) return null;
    return `${familyFilter} (${counted ? "0" : "count unavailable"})`;
}

/** The proven-readiness filters the panel offers, as catalogue query fields. */
export interface ReadinessFilters {
    minVerifiedScience: number;
    minVerifiedSilicon: number;
    verifiedPerfectOnly: boolean;
}

/**
 * Build the catalogue query the panel's filters describe.
 *
 * @param text - The search text.
 * @param family - The chosen family, or `""`.
 * @param behavior - The chosen behaviour tag, or `""`.
 * @param readiness - The proven-readiness floors.
 * @returns The query; defaults are left for the encoder to drop.
 */
export function catalogueQueryFor(
    text: string,
    family: string,
    behavior: string,
    readiness: ReadinessFilters,
): CatalogueQueryParams {
    return {
        text,
        family,
        behavior,
        min_verified_science: readiness.minVerifiedScience,
        min_verified_silicon: readiness.minVerifiedSilicon,
        verified_perfect_only: readiness.verifiedPerfectOnly,
    };
}

/**
 * Order facet counts for display: largest first, then by name.
 *
 * @param counts - Value to count.
 * @returns The entries, in display order.
 */
export function facetEntries(counts: Record<string, number>): [string, number][] {
    return Object.entries(counts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

/**
 * Names the models whose metadata could not be read.
 *
 * Rendered only when the corpus is degraded. The catalogue lists an unreadable
 * model rather than dropping it, so without this notice a fault would be
 * visible only as an entry that refuses to open.
 *
 * @param facets - Catalogue facets, or `null` before they have loaded.
 * @returns The notice, or `null` when the corpus reads cleanly.
 */
export function CatalogueHealth({ facets }: { facets: ModelFacets | null }) {
    if (!facets || facets.invalid_models.length === 0) return null;
    return (
        <div
            role="alert"
            data-testid="catalogue-health"
            style={{
                marginBottom: 4,
                padding: "3px 5px",
                fontSize: "var(--fs-meta)",
                fontFamily: "var(--font-mono)",
                color: "var(--error, #c0392b)",
                border: "1px solid var(--error, #c0392b)",
                borderRadius: "var(--radius)",
            }}
            title={facets.invalid_models.join(", ")}
        >
            {facets.invalid_models.length} of {facets.total} models {facets.invalid_models.length === 1 ? "has" : "have"} unreadable
            metadata and cannot be browsed: {facets.invalid_models.join(", ")}
        </div>
    );
}

/**
 * One toggle in a filter group: a real button, so a keyboard reaches it and a
 * screen reader hears whether it is on.
 *
 * @param props - Whether it is on, what pressing does, its tooltip, an optional
 *   accent colour and its label.
 * @returns The button.
 */
function FilterChip({
    pressed,
    onPress,
    title,
    colour,
    children,
}: {
    pressed: boolean;
    onPress: () => void;
    title: string;
    colour?: string;
    children: ReactNode;
}) {
    return (
        <button
            type="button"
            aria-pressed={pressed}
            onClick={onPress}
            title={title}
            style={{
                fontSize: "var(--fs-meta)",
                padding: "1px 6px",
                // The groups stand close together, so each button is as large as a pointer needs.
                minWidth: 24,
                minHeight: 24,
                borderRadius: 3,
                cursor: "pointer",
                border: "1px solid var(--control-border)",
                background: pressed ? colour ?? "var(--accent)" : "var(--bg-tertiary)",
                color: pressed ? "var(--bg-primary)" : colour ?? "var(--text-muted)",
            }}
        >
            {children}
        </button>
    );
}

/** The line holding a model's name and, when not available, its metadata state. */
const MODEL_ROW_NAME = {
    display: "flex",
    alignItems: "baseline",
    minWidth: 0,
};

/** A model's name, cut with an ellipsis only when it is longer than the list is wide. */
const MODEL_ROW_NAME_TEXT = {
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap" as const,
    minWidth: 0,
};

const MODEL_ROW_BUTTON = {
    display: "block",
    width: "100%",
    padding: 0,
    border: 0,
    background: "transparent",
    color: "inherit",
    font: "inherit",
    textAlign: "left" as const,
    cursor: "pointer",
};

/**
 * The catalogue panel: search, facets, scan, and the model list.
 *
 * @returns The panel.
 */
export default function ModelBrowser() {
    const {
        models,
        selectedModelName,
        modelFilter,
        loadModels,
        selectModel,
        setModelFilter,
    } = useStudioStore();

    const modelScan = useModelScanJob();
    const behaviors = modelScan.state.behaviors;
    const scanMetadata = modelScan.state.scanMetadata;
    const [facets, setFacets] = useState<ModelFacets | null>(null);
    const [facetsFailure, setFacetsFailure] = useState<string | null>(null);
    const [familyFilter, setFamilyFilter] = useState<string>("");
    const [behaviorFilter, setBehaviorFilter] = useState<string>("");
    const [readiness, setReadiness] = useState<ReadinessFilters>({
        minVerifiedScience: 0,
        minVerifiedSilicon: 0,
        verifiedPerfectOnly: false,
    });
    const [query, setQuery] = useState<CatalogueQueryResult | null>(null);
    const [queryError, setQueryError] = useState<string | null>(null);

    useEffect(() => {
        void loadModels();
    }, [loadModels]);
    // The render timing spec reads this mark: the catalogue's rows were drawn
    // for the first time.
    const catalogueMarked = useRef(false);
    useEffect(() => {
        if (catalogueMarked.current || models.length === 0) return;
        catalogueMarked.current = true;
        markRender("catalogue-drawn");
    }, [models]);
    useEffect(() => {
        fetchModelFacets()
            .then(setFacets)
            .catch((error: unknown) => { setFacetsFailure(failureText(error)); });
    }, []);
    useEffect(() => {
        let current = true;
        queryModels(catalogueQueryFor(modelFilter, familyFilter, behaviorFilter, readiness))
            .then((result) => {
                if (!current) return;
                setQuery(result);
                setQueryError(null);
            })
            .catch((error: unknown) => {
                if (!current) return;
                setQuery(null);
                setQueryError(failureText(error));
            });
        // A slower answer to an older query must not replace a newer one.
        return () => { current = false; };
    }, [modelFilter, familyFilter, behaviorFilter, readiness]);

    const matched = useMemo(() => (query === null ? null : new Set(query.models)), [query]);
    const familyCounts = query?.facets.family ?? {};
    const retainedFamily = retainedFamilyLabel(familyCounts, familyFilter, query !== null);

    return (
        <div>
            <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
                <input
                    type="search"
                    id="model-search"
                    aria-label="Search models"
                    placeholder="Search models..."
                    value={modelFilter}
                    onChange={(e) => { setModelFilter(e.target.value); }}
                    style={{
                        flex: 1,
                        padding: "4px 6px",
                        fontSize: "var(--fs-body)",
                        background: "var(--bg-tertiary)",
                        color: "var(--text-primary)",
                        border: "1px solid var(--control-border)",
                        borderRadius: "var(--radius)",
                        // No inline `outline: none` here: an inline style beats
                        // the stylesheet, so it removed the focus ring that
                        // `input:focus-visible` puts back.
                        fontFamily: "var(--font-mono)",
                    }}
                />
                <button
                    type="button"
                    data-testid="model-scan-job-button"
                    onClick={() => { startScanWhenPermitted(modelScan); }}
                    disabled={!modelScan.canSubmit}
                    aria-busy={modelScan.busy}
                    style={{
                        fontSize: "var(--fs-meta)",
                        padding: "2px 6px",
                        background: "var(--bg-tertiary)",
                        color:
                            modelScan.state.phase === "completed"
                                ? "var(--accent)"
                                : "var(--text-muted)",
                        border: "1px solid var(--control-border)",
                        borderRadius: 3,
                        cursor: modelScan.busy ? "wait" : "pointer",
                        opacity: modelScan.busy ? 0.7 : 1,
                    }}
                    title="Submit one asynchronous full-catalogue model scan job and poll its production status route. Coloured dots already show each model's cached measured behaviour."
                >
                    {modelScan.phaseLabel}
                </button>
            </div>

            {modelScan.state.error !== null && (
                <div
                    data-testid="model-scan-job-error"
                    role="alert"
                    style={{
                        fontSize: "var(--fs-meta)",
                        color: "var(--error, #ff5252)",
                        marginBottom: 4,
                    }}
                >
                    {modelScan.state.error}
                </div>
            )}

            {(modelScan.state.phase === "pending"
                || modelScan.state.phase === "running"
                || modelScan.state.phase === "unknown"
                || modelScan.state.phase === "submitting") && (
                <div
                    data-testid="model-scan-job-status"
                    style={{
                        fontSize: "var(--fs-meta)",
                        color: "var(--text-muted)",
                        marginBottom: 4,
                    }}
                >
                    scan job: {modelScan.state.phase}
                    {modelScan.state.jobId !== null
                        ? ` · ${modelScan.state.jobId}`
                        : ""}
                </div>
            )}

            <CatalogueHealth facets={facets} />
            <FailureNote what="It could not be checked whether the metadata of every model can be read." reason={facetsFailure} />

            <select
                aria-label="Filter by family"
                value={familyFilter}
                onChange={(e) => { setFamilyFilter(e.target.value); }}
                style={{
                    width: "100%",
                    marginBottom: 4,
                    padding: "3px 4px",
                    fontSize: "var(--fs-body)",
                    background: "var(--bg-tertiary)",
                    color: "var(--text-primary)",
                    border: "1px solid var(--control-border)",
                    borderRadius: "var(--radius)",
                    fontFamily: "var(--font-mono)",
                }}
            >
                <option value="">All families</option>
                {facetEntries(familyCounts).map(([family, count]) => (
                    <option key={family} value={family}>
                        {family} ({count})
                    </option>
                ))}
                {retainedFamily !== null && <option value={familyFilter}>{retainedFamily}</option>}
            </select>

            {query !== null && Object.keys(query.facets.behavior).length > 0 && (
                <div
                    role="group"
                    aria-label="Filter by declared behaviour"
                    style={{ display: "flex", gap: 3, flexWrap: "wrap", marginBottom: 4 }}
                >
                    <FilterChip
                        pressed={!behaviorFilter}
                        onPress={() => { setBehaviorFilter(""); }}
                        title="Every declared behaviour"
                    >
                        any behaviour
                    </FilterChip>
                    {facetEntries(query.facets.behavior).map(([tag, count]) => (
                        <FilterChip
                            key={tag}
                            pressed={tag === behaviorFilter}
                            onPress={() => { setBehaviorFilter(tag === behaviorFilter ? "" : tag); }}
                            title={`${countText(count, "model")} under the other filters ${count === 1 ? "declares" : "declare"} ${tag}`}
                            colour={BEHAVIOR_COLORS[tag]}
                        >
                            {tag} {count}
                        </FilterChip>
                    ))}
                </div>
            )}

            <div
                role="group"
                aria-label="Filter by proven science readiness"
                style={{ display: "flex", gap: 3, marginBottom: 4, flexWrap: "wrap" }}
            >
                {[
                    { tier: 0, label: "any science" },
                    { tier: 3, label: "S3+ proven" },
                    { tier: 5, label: "S5 proven" },
                ].map((o) => (
                    <FilterChip
                        key={`s-${o.tier}`}
                        pressed={readiness.minVerifiedScience === o.tier}
                        onPress={() => { setReadiness({ ...readiness, minVerifiedScience: o.tier }); }}
                        title={
                            o.tier === 0
                                ? "No science floor"
                                : `Science tier S${o.tier} or higher, proven by fresh facet receipts; a declared tier is not enough`
                        }
                    >
                        {o.label}
                    </FilterChip>
                ))}
            </div>

            <div
                role="group"
                aria-label="Filter by proven silicon readiness"
                style={{ display: "flex", gap: 3, marginBottom: 4, flexWrap: "wrap" }}
            >
                {[
                    { tier: 0, label: "any silicon" },
                    { tier: 1, label: "H1+ proven" },
                ].map((o) => (
                    <FilterChip
                        key={`h-${o.tier}`}
                        pressed={readiness.minVerifiedSilicon === o.tier}
                        onPress={() => { setReadiness({ ...readiness, minVerifiedSilicon: o.tier }); }}
                        title={
                            o.tier === 0
                                ? "No silicon floor (includes models not enrolled on silicon)"
                                : "Silicon tier H1 or higher, proven by fresh facet receipts"
                        }
                    >
                        {o.label}
                    </FilterChip>
                ))}
                <FilterChip
                    pressed={readiness.verifiedPerfectOnly}
                    onPress={() => {
                        setReadiness({ ...readiness, verifiedPerfectOnly: !readiness.verifiedPerfectOnly });
                    }}
                    title="Proven at S5 and at the model's declared terminal silicon tier"
                >
                    perfect, proven{query !== null ? ` ${query.facets.verified_perfect}` : ""}
                </FilterChip>
            </div>

            {queryError !== null && (
                <div role="alert" style={{ fontSize: "var(--fs-meta)", color: "var(--error, #ff5252)", marginBottom: 4 }}>
                    Catalogue query failed: {queryError}. The list below is not filtered.
                </div>
            )}

            <CatalogueResults
                models={models}
                matched={matched}
                behaviors={behaviors}
                scanMetadata={scanMetadata}
                selectedModelName={selectedModelName}
                selectModel={selectModel}
            />
        </div>
    );
}

/** The current catalogue and scan with the selection owned by the workbench. */
interface CatalogueResultsProps {
    models: ModelSummary[];
    matched: ReadonlySet<string> | null;
    behaviors: Record<string, ModelBehavior>;
    scanMetadata: ModelScanMetadata | null;
    selectedModelName: string;
    selectModel: (name: string) => Promise<void>;
}

/**
 * Render the matching rows and filter them by the measured firing pattern.
 *
 * @param props - Catalogue entries, scan evidence and model selection.
 * @returns The pattern controls, evidence, rows and visible count.
 */
export function CatalogueResults({
    models, matched, behaviors, scanMetadata, selectedModelName, selectModel,
}: CatalogueResultsProps) {
    const [patternFilter, setPatternFilter] = useState<string>("");
    // Unique across the whole catalogue, not the filtered list, so a label
    // does not change as the filter narrows the rows around it.
    const labels = useMemo(() => shortModelLabels(models.map((m) => m.name)), [models]);
    // Prefix of each row's name, state and contract ids, unique to this list.
    const rowIdBase = useId();
    const grouped = useMemo(
        () => filterAndGroupModels(models, { matched, patternFilter, behaviors }),
        [models, matched, patternFilter, behaviors],
    );

    const totalFiltered = Object.values(grouped).reduce(
        (s, g) => s + g.length,
        0,
    );
    const patterns = [
        ...new Set(Object.values(behaviors).map((b) => b.pattern)),
    ].sort();

    return (
        <>
            {patterns.length > 0 && (
                <div
                    role="group"
                    aria-label="Filter by firing pattern"
                    style={{
                        display: "flex",
                        gap: 3,
                        flexWrap: "wrap",
                        marginBottom: 4,
                    }}
                >
                    <button
                        type="button"
                        aria-pressed={!patternFilter}
                        onClick={() => { setPatternFilter(""); }}
                        style={{
                            border: 0,
                            fontSize: "var(--fs-meta)",
                            padding: "1px 5px",
                            borderRadius: 3,
                            cursor: "pointer",
                            background: !patternFilter
                                ? "var(--accent)"
                                : "var(--bg-tertiary)",
                            color: !patternFilter
                                ? "var(--bg-primary)"
                                : "var(--text-muted)",
                        }}
                    >
                        all
                    </button>
                    {patterns.map((p) => (
                        <button
                            type="button"
                            key={p}
                            aria-pressed={p === patternFilter}
                            onClick={() => { setPatternFilter(p === patternFilter ? "" : p); }
                            }
                            style={{
                                border: 0,
                                fontSize: "var(--fs-meta)",
                                padding: "1px 5px",
                                borderRadius: 3,
                                cursor: "pointer",
                                background:
                                    p === patternFilter
                                        ? PATTERN_COLORS[p] ?? "var(--accent)"
                                        : "var(--bg-tertiary)",
                                color:
                                    p === patternFilter
                                        ? "var(--bg-primary)"
                                        : PATTERN_COLORS[p] ??
                                          "var(--text-muted)",
                            }}
                        >
                            {firingPatternText(p)}
                        </button>
                    ))}
                </div>
            )}

            {scanMetadata && (
                <EvidenceSummaryStrip
                    variant="grid"
                    items={buildModelScanEvidenceItems(scanMetadata)}
                />
            )}

            <div style={{ maxHeight: 290, overflowY: "auto" }}>
                {Object.entries(grouped)
                    .sort(([a], [b]) => a.localeCompare(b))
                    .map(([cat, ms]) => (
                        <div key={cat}>
                            <div
                                style={{
                                    fontSize: "var(--fs-meta)",
                                    fontWeight: 700,
                                    color: "var(--accent)",
                                    padding: "3px 4px 1px",
                                    textTransform: "uppercase",
                                    letterSpacing: "0.05em",
                                }}
                            >
                                {cat} ({ms.length})
                            </div>
                            <div role="list" aria-label={`${cat} models`}>
                            {ms.map((m) => {
                                const beh = behaviors[m.name];
                                const selected = m.name === selectedModelName;
                                const rowId = `${rowIdBase}-${m.name}`;
                                const showsState = m.metadata_state !== "available";
                                return (
                                    <div
                                        key={m.name}
                                        role="listitem"
                                        style={{
                                            padding: "2px 8px",
                                            fontSize: "var(--fs-body)",
                                            fontFamily: "var(--font-mono)",
                                            borderRadius: 3,
                                            background: selected
                                                ? "var(--accent-dim)"
                                                : "transparent",
                                            color: selected
                                                ? "var(--accent)"
                                                : "var(--text-secondary)",
                                        }}
                                    >
                                        <div>
                                            <button
                                                type="button"
                                                className="model-row-select"
                                                aria-current={selected ? "true" : undefined}
                                                aria-labelledby={
                                                    showsState ? `${rowId}-name ${rowId}-state` : `${rowId}-name`
                                                }
                                                aria-describedby={`${rowId}-contract`}
                                                style={MODEL_ROW_BUTTON}
                                                title={m.description ? `${m.name}: ${m.description}` : m.name}
                                                id={rowId}
                                                onClick={() => { void selectModel(m.name); }}
                                            >
                                                <span style={MODEL_ROW_NAME}>
                                                    <span id={`${rowId}-name`} style={MODEL_ROW_NAME_TEXT}>{modelLabel(labels, m.name)}</span>
                                                    {showsState && (
                                                        <>
                                                            {" "}
                                                            <span
                                                                id={`${rowId}-state`}
                                                                data-testid={`model-metadata-state-${m.name}`}
                                                                title={
                                                                    m.metadata_error ??
                                                                    "no committed descriptor; described by code introspection"
                                                                }
                                                                style={{
                                                                    marginLeft: 4,
                                                                    fontSize: "var(--fs-meta)",
                                                                    color:
                                                                        m.metadata_state === "invalid"
                                                                            ? "var(--error, #c0392b)"
                                                                            : "var(--text-muted)",
                                                                }}
                                                            >
                                                                [{m.metadata_state}]
                                                            </span>
                                                        </>
                                                    )}
                                                </span>
                                            </button>
                                            <label
                                                htmlFor={rowId}
                                                style={{
                                                    display: "block",
                                                    cursor: "pointer",
                                                    maxWidth: 330,
                                                    overflow: "hidden",
                                                    textOverflow: "ellipsis",
                                                    whiteSpace: "nowrap",
                                                    color: "var(--text-muted)",
                                                    fontSize: "var(--fs-meta)",
                                                }}
                                                title={`validation ${m.validation_metric}; integrator ${m.integration_method}; terminal ${m.terminal_silicon_tier || "none"}: ${m.terminal_reason || "no terminal silicon target declared"}`}
                                            >
                                                <span id={`${rowId}-contract`} data-testid={`model-contract-${m.name}`}>
                                                    validation {m.validation_metric} · integrator{" "}
                                                    {m.integration_method} · terminal{" "}
                                                    {m.terminal_silicon_tier || "none"}:{" "}
                                                    {m.terminal_reason || "no terminal silicon target declared"}
                                                </span>
                                            </label>
                                        </div>
                                        {/* On a line of their own: beside the name they left it no room. */}
                                        <span
                                            style={{
                                                display: "flex",
                                                flexWrap: "wrap",
                                                columnGap: 4,
                                                alignItems: "center",
                                            }}
                                        >
                                            <DualAxisBadge
                                                science={{ declared: m.science_label, verified: m.verified_science_label, tier: m.verified_science_tier }}
                                                silicon={{ declared: m.silicon_label, verified: m.verified_silicon_label, tier: m.verified_silicon_tier }}
                                            />
                                            <EvidenceTierBadge
                                                tier={m.tier}
                                                evidenceKind={m.evidence_kind}
                                            />
                                            {m.provenance?.doi && (
                                                <a
                                                    href={`https://doi.org/${m.provenance.doi}`}
                                                    target="_blank"
                                                    rel="noreferrer"
                                                    aria-label={`DOI ${m.provenance.doi} (${m.name} source)`}
                                                    title={`DOI ${m.provenance.doi}`}
                                                    // The name of the next model starts right below: the link takes the room a pointer needs.
                                                    style={{
                                                        display: "inline-flex",
                                                        alignItems: "center",
                                                        justifyContent: "center",
                                                        minWidth: 24,
                                                        minHeight: 24,
                                                        fontSize: "var(--fs-meta)",
                                                        color: "var(--accent)",
                                                        textDecoration: "none",
                                                    }}
                                                >
                                                    DOI
                                                </a>
                                            )}
                                            {m.behavior_tags.length > 0 && (
                                                <span
                                                    title={`measured behaviour: ${m.behavior_tags.join(", ")}`}
                                                    style={{
                                                        display: "flex",
                                                        gap: 2,
                                                        alignItems: "center",
                                                    }}
                                                >
                                                    {m.behavior_tags
                                                        .slice(0, 4)
                                                        .map((t) => (
                                                            <span
                                                                key={t}
                                                                style={{
                                                                    width: 5,
                                                                    height: 5,
                                                                    borderRadius:
                                                                        "50%",
                                                                    background:
                                                                        BEHAVIOR_COLORS[
                                                                            t
                                                                        ] ??
                                                                        "var(--bg-tertiary)",
                                                                }}
                                                            />
                                                        ))}
                                                </span>
                                            )}
                                            <span
                                                title={`maturity: ${m.maturity}`}
                                                style={{
                                                    width: 6,
                                                    height: 6,
                                                    borderRadius: "50%",
                                                    background:
                                                        MATURITY_COLORS[
                                                            m.maturity
                                                        ] ??
                                                        "var(--bg-tertiary)",
                                                }}
                                            />
                                            {beh && (
                                                <span
                                                    style={{
                                                        fontSize: "var(--fs-meta)",
                                                        padding: "0 3px",
                                                        borderRadius: 2,
                                                        background:
                                                            PATTERN_COLORS[
                                                                beh.pattern
                                                            ] ??
                                                            "var(--bg-tertiary)",
                                                        color: "var(--bg-primary)",
                                                        fontWeight: 600,
                                                    }}
                                                >
                                                    {firingPatternText(beh.pattern, beh.spike_count)}
                                                </span>
                                            )}
                                            {/* The count, not the names: a comma-joined list of
                                                up to 26 state variables cannot wrap and pushed
                                                the whole panel sideways. The names stay in the title. */}
                                            <span
                                                title={`state variables: ${m.state_var_names.join(", ")}`}
                                                style={{
                                                    color: "var(--text-muted)",
                                                    fontSize: "var(--fs-meta)",
                                                    whiteSpace: "nowrap",
                                                }}
                                            >
                                                {m.state_var_names.length}{" "}
                                                {m.state_var_names.length === 1 ? "state" : "states"}
                                                {" · "}{m.n_params}{" "}
                                                {m.n_params === 1 ? "param" : "params"}
                                            </span>
                                        </span>
                                    </div>
                                );
                            })}
                            </div>
                        </div>
                    ))}
            </div>
            <div
                style={{
                    fontSize: "var(--fs-meta)",
                    color: "var(--text-muted)",
                    marginTop: 3,
                }}
            >
                {/* The count alone is the status: it answers each search, while the
                    behaviour tally only changes when a scan completes. */}
                <span role="status">{totalFiltered}/{models.length} models</span>
                {Object.keys(behaviors).length > 0 &&
                    ` · ${Object.values(behaviors).filter((b) => b.pattern === "tonic").length} tonic · ${Object.values(behaviors).filter((b) => b.pattern === "bursting").length} bursting · ${Object.values(behaviors).filter((b) => b.pattern === "silent").length} silent`}
            </div>
        </>
    );
}
