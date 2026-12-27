/* eslint-disable */
/**
 * Generated `api` utility.
 *
 * THIS CODE IS AUTOMATICALLY GENERATED.
 *
 * To regenerate, run `npx convex dev`.
 * @module
 */

import type * as auth from "../auth.js";
import type * as bots from "../bots.js";
import type * as catchup from "../catchup.js";
import type * as games from "../games.js";
import type * as lib_attribution from "../lib/attribution.js";
import type * as lib_auth from "../lib/auth.js";
import type * as lib_bots from "../lib/bots.js";
import type * as lib_catchup from "../lib/catchup.js";
import type * as lib_clock from "../lib/clock.js";
import type * as lib_codes from "../lib/codes.js";
import type * as lib_commands from "../lib/commands.js";
import type * as lib_engineValidators from "../lib/engineValidators.js";
import type * as lib_errors from "../lib/errors.js";
import type * as lib_heuristic from "../lib/heuristic.js";
import type * as lib_presence from "../lib/presence.js";
import type * as lib_projection from "../lib/projection.js";
import type * as lib_random from "../lib/random.js";
import type * as lib_rateLimits from "../lib/rateLimits.js";
import type * as lib_rooms from "../lib/rooms.js";
import type * as lib_seats from "../lib/seats.js";
import type * as lib_store from "../lib/store.js";
import type * as presence from "../presence.js";
import type * as results from "../results.js";
import type * as rooms from "../rooms.js";
import type * as timers from "../timers.js";
import type * as users from "../users.js";

import type {
  ApiFromModules,
  FilterApi,
  FunctionReference,
} from "convex/server";

declare const fullApi: ApiFromModules<{
  auth: typeof auth;
  bots: typeof bots;
  catchup: typeof catchup;
  games: typeof games;
  "lib/attribution": typeof lib_attribution;
  "lib/auth": typeof lib_auth;
  "lib/bots": typeof lib_bots;
  "lib/catchup": typeof lib_catchup;
  "lib/clock": typeof lib_clock;
  "lib/codes": typeof lib_codes;
  "lib/commands": typeof lib_commands;
  "lib/engineValidators": typeof lib_engineValidators;
  "lib/errors": typeof lib_errors;
  "lib/heuristic": typeof lib_heuristic;
  "lib/presence": typeof lib_presence;
  "lib/projection": typeof lib_projection;
  "lib/random": typeof lib_random;
  "lib/rateLimits": typeof lib_rateLimits;
  "lib/rooms": typeof lib_rooms;
  "lib/seats": typeof lib_seats;
  "lib/store": typeof lib_store;
  presence: typeof presence;
  results: typeof results;
  rooms: typeof rooms;
  timers: typeof timers;
  users: typeof users;
}>;

/**
 * A utility for referencing Convex functions in your app's public API.
 *
 * Usage:
 * ```js
 * const myFunctionReference = api.myModule.myFunction;
 * ```
 */
export declare const api: FilterApi<
  typeof fullApi,
  FunctionReference<any, "public">
>;

/**
 * A utility for referencing Convex functions in your app's internal API.
 *
 * Usage:
 * ```js
 * const myFunctionReference = internal.myModule.myFunction;
 * ```
 */
export declare const internal: FilterApi<
  typeof fullApi,
  FunctionReference<any, "internal">
>;

export declare const components: {
  auth: import("@convex-dev/auth/_generated/component.js").ComponentApi<"auth">;
  authGoogle: import("@convex-dev/auth/components/google/_generated/component.js").ComponentApi<"authGoogle">;
  authPassword: import("@convex-dev/auth/components/password/_generated/component.js").ComponentApi<"authPassword">;
  authEmail: import("@convex-dev/auth/components/email/_generated/component.js").ComponentApi<"authEmail">;
  resend: import("@convex-dev/resend/_generated/component.js").ComponentApi<"resend">;
  rateLimiter: import("@convex-dev/rate-limiter/_generated/component.js").ComponentApi<"rateLimiter">;
};
