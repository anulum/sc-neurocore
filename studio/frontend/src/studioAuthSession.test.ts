// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio browser auth token persistence tests

import { describe, expect, it } from "vitest";

import {
  STUDIO_AUTH_STORAGE_KEY,
  browserSessionTokenStorage,
  clearStoredStudioAuthToken,
  readStoredStudioAuthToken,
  studioAuthFailureState,
  studioAuthLoadingState,
  studioAuthLogoutCompleteState,
  studioAuthLogoutFailureState,
  studioAuthSessionLoadedState,
  studioAuthUnauthenticatedState,
  storeStudioAuthToken,
  syncStoredStudioAuthToken,
  unauthenticatedStudioAuthSession,
  type StudioAuthTokenStorage,
} from "./studioAuthSession";

/**
 * Build a token storage holding the given token.
 *
 * @param initialToken - What it starts with.
 * @returns The storage.
 */
function createStorage(initialToken: string | null = null): StudioAuthTokenStorage {
  const values = new Map<string, string>();
  if (initialToken !== null) {
    values.set(STUDIO_AUTH_STORAGE_KEY, initialToken);
  }
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => {
      values.set(key, value);
    },
    removeItem: (key: string) => {
      values.delete(key);
    },
  };
}

describe("Studio auth token persistence", () => {
  it("treats unavailable browser storage as an unauthenticated session", () => {
    const syncedTokens: (string | null)[] = [];
    const setToken = (token: string | null): void => {
      syncedTokens.push(token);
    };

    expect(readStoredStudioAuthToken(null)).toBeNull();
    expect(syncStoredStudioAuthToken(setToken, null)).toBeNull();
    storeStudioAuthToken("session-token", null);
    clearStoredStudioAuthToken(null);

    expect(syncedTokens).toEqual([null]);
  });

  it("reads, stores, and clears the Studio bearer token", () => {
    const storage = createStorage();

    expect(readStoredStudioAuthToken(storage)).toBeNull();

    storeStudioAuthToken("session-token", storage);
    expect(readStoredStudioAuthToken(storage)).toBe("session-token");

    clearStoredStudioAuthToken(storage);
    expect(readStoredStudioAuthToken(storage)).toBeNull();
  });

  it("keeps the token in the session storage of the page, and nowhere where a runtime has none", () => {
    const own = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
    if (own === undefined) throw new Error("This runtime has no session storage.");
    try {
      storeStudioAuthToken("session-token");
      expect(sessionStorage.getItem(STUDIO_AUTH_STORAGE_KEY)).toBe("session-token");
      expect(browserSessionTokenStorage()).toBe(sessionStorage);

      Reflect.deleteProperty(globalThis, "sessionStorage");
      expect([browserSessionTokenStorage(), readStoredStudioAuthToken()]).toEqual([null, null]);
      storeStudioAuthToken("another token");
      clearStoredStudioAuthToken();
    } finally { Object.defineProperty(globalThis, "sessionStorage", own); }
    // What was asked while there was none has not reached the storage.
    expect(readStoredStudioAuthToken()).toBe("session-token");
    clearStoredStudioAuthToken();
    expect(readStoredStudioAuthToken()).toBeNull();
  });

  it("syncs the persisted browser token into the API client state", () => {
    const storage = createStorage("persisted-token");
    const syncedTokens: (string | null)[] = [];
    const setToken = (token: string | null): void => {
      syncedTokens.push(token);
    };

    expect(syncStoredStudioAuthToken(setToken, storage)).toBe("persisted-token");

    expect(syncedTokens).toEqual(["persisted-token"]);
  });

  it("builds the canonical unauthenticated browser session state", () => {
    expect(unauthenticatedStudioAuthSession()).toEqual({
      authenticated: false,
      principal_id: null,
      roles: [],
    });
    expect(studioAuthUnauthenticatedState()).toEqual({
      authSession: {
        authenticated: false,
        principal_id: null,
        roles: [],
      },
    });
  });

  it("builds loading and loaded state patches", () => {
    const session = { authenticated: true, principal_id: "operator", roles: ["studio.admin"] };

    expect(studioAuthLoadingState()).toEqual({
      authError: null,
      authLoading: true,
    });
    expect(studioAuthSessionLoadedState(session)).toEqual({
      authError: null,
      authLoading: false,
      authSession: session,
    });
  });

  it("builds failure state patches with error and fallback messages", () => {
    expect(studioAuthFailureState(new Error("session expired"), "Session check failed"))
      .toEqual({
        authError: "session expired",
        authLoading: false,
        authSession: {
          authenticated: false,
          principal_id: null,
          roles: [],
        },
      });
    expect(studioAuthFailureState("bad", "Login failed").authError).toBe("Login failed");
    expect(studioAuthFailureState(new Error(""), "Login failed").authError).toBe("Login failed");
  });

  it("builds logout completion without clearing a prior logout error", () => {
    expect(studioAuthLogoutCompleteState()).toEqual({
      authLoading: false,
      authSession: {
        authenticated: false,
        principal_id: null,
        roles: [],
      },
    });
  });

  it("builds logout failure state patches with error and fallback messages", () => {
    expect(studioAuthLogoutFailureState(new Error("logout request failed")))
      .toEqual({ authError: "logout request failed" });
    expect(studioAuthLogoutFailureState("bad")).toEqual({ authError: "Logout failed" });
    expect(studioAuthLogoutFailureState(new Error(""))).toEqual({ authError: "Logout failed" });
  });
});
