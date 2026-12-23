// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — standalone Studio application and local editor

import { loader } from "@monaco-editor/react";
import App from "./App";
import { useStudioStore } from "./stores/studio";

const editorPath = `${import.meta.env.BASE_URL}vs`;
loader.config({ paths: { vs: new URL(editorPath, import.meta.url).href } });

/**
 * Mount the backend workspace and configure its packaged editor assets.
 *
 * Once the person has signed out, nothing of the workspace is left on view. The service may take its
 * time to confirm that and to send the fresh page, and somebody else may be at the screen by then.
 *
 * @returns The standalone Studio workspace, or the word that it is being left.
 */
export default function StandaloneStudioPanel() {
  const signedOut = useStudioStore((state) => state.signedOut);
  return signedOut ? <p role="status">Signing out…</p> : <App />;
}
